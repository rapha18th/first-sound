/* nzeved: the Nzeve service for QNX 8.0.
 *   cat /dev/nzeve                      one line per scored window; a reader waits for the next one
 *   echo "enrol kombi 6" > /dev/nzeve   learn the next 6 fresh, non-overlapping 10 s windows as healthy
 *   echo "reset" > /dev/nzeve
 * Readers never hold a server thread: a blocked read is parked with _RESMGR_NOREPLY and answered with
 * MsgReply when the next score exists. io_unblock releases a parked reader (Ctrl-C, timeouts).
 * Source: /dev/vsnd/pcm0c (S16LE mono; format checked against /dev/vsnd/stats) or a WAV looped (-s file.wav).
 * Usage: nzeved [-s source] [-r capture_rate] [-H hop_seconds]
 * SPDX-License-Identifier: Apache-2.0 */
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#define THREAD_POOL_PARAM_T dispatch_context_t
#include <sys/dispatch.h>
#include <sys/iofunc.h>
#include <sys/neutrino.h>

#include "logmel.h"
#include "nz_model.h"
#include "score.h"
#include "wav.h"

#define WIN_S 10
#define MAX_WAIT 64
#define MIN_ENROL 4

static const char *g_src = "/dev/vsnd/pcm0c";
static int g_rate = 16000, g_hop = 2;
static float *g_ring;
static long g_ring_n, g_written;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static nz_machine g_mach;
static int g_enrol_left;
static long g_enrol_next;              /* sample count at which the next enrolment window is complete */
static unsigned g_enrol_gen;           /* bumped by every enrol or reset; stale inferences are discarded */
/* at: stream position (samples captured) at the end of the window this line describes; for no-audio, the position
   where audio stopped. It ties every line to the exact audio it scored, with no clock involved. */
static struct { long seq; double score; const char *state; double infer_ms; int enrolled; long at; } g_res;
static int g_timing;                                      /* -t: append infer_ms (local diagnostics only) */
static int g_cap_err;                  /* capture is failing (EIO from a dead device): readers are told no-audio */
static struct { rcvid_t rcvid; long *seen; size_t want; } g_wait[MAX_WAIT];
static int g_nwait;

static void die(const char *what) { perror(what); exit(1); }

static void push(const int16_t *s, int n) {
    pthread_mutex_lock(&mu);
    for (int i = 0; i < n; i++) g_ring[(g_written + i) % g_ring_n] = s[i] / 32768.0f;
    g_written += n;
    pthread_mutex_unlock(&mu);
}

/* Check the capture stream format the driver reports: "stream N capture rate R ch C ..." */
static void verify_vsnd_format(void) {
    FILE *f = fopen("/dev/vsnd/stats", "r");
    if (!f) { fprintf(stderr, "nzeved: no /dev/vsnd/stats, assuming %d Hz mono\n", g_rate); return; }
    char line[256];
    int ok = 0;
    while (fgets(line, sizeof line, f)) {
        int id, rate, ch;
        if (sscanf(line, "stream %d capture rate %d ch %d", &id, &rate, &ch) == 3 && !ok) {   /* first capture stream */
            if (ch != 1) { fprintf(stderr, "nzeved: capture has %d channels, need mono\n", ch); exit(1); }
            if (rate < 8000 || rate > 192000) { fprintf(stderr, "nzeved: driver reports %d Hz, refusing\n", rate); exit(1); }
            if (rate != g_rate) { fprintf(stderr, "nzeved: capture runs at %d Hz, using that\n", rate); g_rate = rate; }
            ok = 1;
        }
    }
    fclose(f);
    if (!ok) { fprintf(stderr, "nzeved: driver reports no capture stream\n"); exit(1); }
}

static void *capture(void *arg) {
    (void)arg;
    int16_t buf[1024];
    const char *ext = strrchr(g_src, '.');
    if (ext && !strcmp(ext, ".wav")) {                       /* replay a WAV in real time, looped */
        int n, sr, m;
        float *y = wav_read(g_src, &n, &sr);
        if (!y || n <= 0) { fprintf(stderr, "nzeved: cannot read %s\n", g_src); exit(1); }
        float *x = resample_linear(y, n, sr, g_rate, &m);
        free(y);
        int k = 0;
        if (!x || m <= 0) { fprintf(stderr, "nzeved: empty audio in %s\n", g_src); exit(1); }
        for (long pos = 0;; pos = (pos + k) % m) {
            k = m - pos < 1024 ? (int)(m - pos) : 1024;
            for (int i = 0; i < k; i++) {
                float v = x[pos + i];
                v = v > 1.f ? 1.f : (v < -1.f ? -1.f : v);
                buf[i] = (int16_t)(v * 32767.0f);
            }
            push(buf, k);
            long ns = (long)(1e9 * (double)k / g_rate);
            struct timespec t = {ns / 1000000000L, ns % 1000000000L};
            nanosleep(&t, NULL);
        }
    }
    int fd = open(g_src, O_RDONLY);
    if (fd < 0) die(g_src);
    uint8_t raw[2048 + 1];
    int carry = 0;                                        /* a byte left from an odd-sized read */
    for (;;) {
        ssize_t r = read(fd, raw + carry, sizeof raw - 1 - carry);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {                                     /* dead device or end of data: say so once, reopen, retry */
            int e = r < 0 ? errno : 0;
            pthread_mutex_lock(&mu);
            int was = g_cap_err;
            g_cap_err = 1;
            pthread_mutex_unlock(&mu);
            if (!was) fprintf(stderr, "nzeved: capture failed (%s); reporting no-audio and reopening\n", e ? strerror(e) : "no data");
            close(fd);
            sleep(1);
            while ((fd = open(g_src, O_RDONLY)) < 0) sleep(1);
            carry = 0;
            continue;
        }
        if (g_cap_err) {
            pthread_mutex_lock(&mu);
            g_cap_err = 0;
            pthread_mutex_unlock(&mu);
            fprintf(stderr, "nzeved: capture is back\n");
        }
        int total = carry + (int)r, samples = total / 2;
        memcpy(buf, raw, (size_t)samples * 2);
        push(buf, samples);
        carry = total & 1;
        if (carry) raw[0] = raw[total - 1];
    }
    return NULL;
}

static int format_line(char *out, size_t cap) {
    int n = g_timing
        ? snprintf(out, cap, "seq=%ld machine=%s score=%.2f state=%s enrolled=%d at=%ld infer_ms=%.0f\n",
                   g_res.seq, g_mach.name[0] ? g_mach.name : "-", g_res.score, g_res.state, g_res.enrolled, g_res.at,
                   g_res.infer_ms)
        : snprintf(out, cap, "seq=%ld machine=%s score=%.2f state=%s enrolled=%d at=%ld\n",
                   g_res.seq, g_mach.name[0] ? g_mach.name : "-", g_res.score, g_res.state, g_res.enrolled, g_res.at);
    return n < 0 ? 0 : (n >= (int)cap ? (int)cap - 1 : n);
}

/* New line: bump seq and answer every parked reader, within its buffer. Caller holds mu. */
static void publish_locked(void) {
    g_res.seq++;
    char line[256];
    int n = format_line(line, sizeof line);
    for (int i = 0; i < g_nwait; i++) {
        *g_wait[i].seen = g_res.seq;
        size_t len = (size_t)n < g_wait[i].want ? (size_t)n : g_wait[i].want;
        MsgReply(g_wait[i].rcvid, (long)len, line, len);
    }
    g_nwait = 0;
}

static void *infer(void *arg) {
    (void)arg;
    float *win = malloc(sizeof(float) * (size_t)g_ring_n), *mel = malloc(sizeof(float) * NZ_MELS * NZ_FRAMES), emb[NZ_EMB];
    if (!win || !mel) die("malloc");
    long last = 0;
    int scored = 0;
    for (;;) {
        sleep(scored ? (unsigned)g_hop : 1);               /* first line as soon as the window fills, then every hop */
        pthread_mutex_lock(&mu);
        long w = g_written;
        int enrolling = g_enrol_left > 0;
        unsigned gen = g_enrol_gen;
        if (g_cap_err && w == last) {                       /* no new audio: a monitor must say so, not go quiet */
            g_res.score = 0;
            g_res.state = "no-audio";
            g_res.enrolled = g_mach.n;
            g_res.at = w;
            publish_locked();
            scored = 1;
            pthread_mutex_unlock(&mu);
            continue;
        }
        if (w < g_ring_n || w == last || (enrolling && w < g_enrol_next)) { pthread_mutex_unlock(&mu); continue; }
        scored = 1;
        for (long i = 0; i < g_ring_n; i++) win[i] = g_ring[(w + i) % g_ring_n];
        pthread_mutex_unlock(&mu);
        last = w;
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        int m;
        float *x = resample_linear(win, (int)g_ring_n, g_rate, NZ_SR, &m);
        if (!x || m <= 0) { free(x); continue; }
        nz_logmel(x, m, mel);
        free(x);
        nz_quant_input(mel);
        nz_embed(emb);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        pthread_mutex_lock(&mu);
        if (gen != g_enrol_gen) { pthread_mutex_unlock(&mu); continue; }   /* enrol/reset arrived mid-inference */
        if (enrolling && g_enrol_left > 0) {
            nz_enrol(&g_mach, emb);
            g_enrol_left--;
            g_enrol_next = w + g_ring_n;                   /* next window shares no samples with this one */
            g_res.score = 0;
            g_res.state = g_enrol_left ? "enrolling" : "enrolled";
        } else if (g_mach.n >= MIN_ENROL) {
            if (g_mach.sd < 1e-6 || g_mach.rsd < 1e-6) {   /* no spread in either part: nothing to score against */
                g_res.score = 0;
                g_res.state = "enrol-degenerate";
            } else {
                g_res.score = nz_score(&g_mach, emb);
                g_res.state = nz_state(g_res.score);
            }
        } else {
            g_res.score = 0;
            g_res.state = "not-enrolled";
        }
        g_res.enrolled = g_mach.n;
        g_res.at = w;
        g_res.infer_ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
        publish_locked();
        pthread_mutex_unlock(&mu);
    }
    return NULL;
}

typedef struct { iofunc_ocb_t base; long seen; } ocb_t;
static IOFUNC_OCB_T *ocb_calloc(resmgr_context_t *ctp, IOFUNC_ATTR_T *attr) { (void)ctp; (void)attr; return calloc(1, sizeof(ocb_t)); }
static void ocb_free(IOFUNC_OCB_T *o) { free(o); }

static int io_read(resmgr_context_t *ctp, io_read_t *msg, RESMGR_OCB_T *ocb) {
    int st = iofunc_read_verify(ctp, msg, ocb, NULL);
    if (st != EOK) return st;
    if ((msg->i.xtype & _IO_XTYPE_MASK) != _IO_XTYPE_NONE) return ENOSYS;
    ocb_t *o = (ocb_t *)ocb;
    char line[256];
    if (_IO_READ_GET_NBYTES(msg) == 0) { _IO_SET_READ_NBYTES(ctp, 0); return EOK; }
    pthread_mutex_lock(&mu);
    if (g_res.seq > o->seen) {
        int n = format_line(line, sizeof line);
        o->seen = g_res.seq;
        pthread_mutex_unlock(&mu);
        size_t want = _IO_READ_GET_NBYTES(msg);
        if ((size_t)n > want) n = (int)want;
        if (resmgr_msgwrite(ctp, line, (size_t)n, 0) == -1) return errno;
        _IO_SET_READ_NBYTES(ctp, n);
        return EOK;
    }
    if ((o->base.ioflag & O_NONBLOCK) || (msg->i.xtype & _IO_XFLAG_NONBLOCK)) { pthread_mutex_unlock(&mu); return EAGAIN; }
    if (g_nwait >= MAX_WAIT) { pthread_mutex_unlock(&mu); return EBUSY; }
    g_wait[g_nwait].rcvid = ctp->rcvid;
    g_wait[g_nwait].seen = &o->seen;
    g_wait[g_nwait].want = _IO_READ_GET_NBYTES(msg);
    g_nwait++;
    pthread_mutex_unlock(&mu);
    return _RESMGR_NOREPLY;
}

static int io_unblock(resmgr_context_t *ctp, io_pulse_t *msg, RESMGR_OCB_T *ocb) {
    (void)msg; (void)ocb;
    struct _msg_info info;
    if (MsgInfo(ctp->rcvid, &info) == -1 || !(info.flags & _NTO_MI_UNBLOCK_REQ)) return _RESMGR_NOREPLY;
    pthread_mutex_lock(&mu);
    for (int i = 0; i < g_nwait; i++) {
        if (g_wait[i].rcvid == ctp->rcvid) {
            MsgError(ctp->rcvid, EINTR);
            g_wait[i] = g_wait[--g_nwait];
            break;
        }
    }
    pthread_mutex_unlock(&mu);
    return _RESMGR_NOREPLY;
}

static int io_close(resmgr_context_t *ctp, void *reserved, RESMGR_OCB_T *ocb) {
    pthread_mutex_lock(&mu);                               /* drop any parked read that points at this OCB */
    for (int i = 0; i < g_nwait; i++)
        if (g_wait[i].seen == &((ocb_t *)ocb)->seen) { MsgError(g_wait[i].rcvid, EBADF); g_wait[i--] = g_wait[--g_nwait]; }
    pthread_mutex_unlock(&mu);
    return iofunc_close_ocb_default(ctp, reserved, ocb);
}

static int io_write(resmgr_context_t *ctp, io_write_t *msg, RESMGR_OCB_T *ocb) {
    int st = iofunc_write_verify(ctp, msg, ocb, NULL);
    if (st != EOK) return st;
    if ((msg->i.xtype & _IO_XTYPE_MASK) != _IO_XTYPE_NONE) return ENOSYS;
    char cmd[128] = {0};
    size_t n = _IO_WRITE_GET_NBYTES(msg);
    if (n == 0 || n >= sizeof cmd) return EINVAL;
    if (resmgr_msgget(ctp, cmd, n, sizeof(msg->i)) == -1) return errno;
    char name[32] = "machine";
    int k = 6;
    for (char *c = cmd; *c; c++) if (*c == 10 || *c == 13) *c = 0;
    pthread_mutex_lock(&mu);
    char kstr[16] = "", extra[8] = "";
    int nf = !strncmp(cmd, "enrol ", 6) ? sscanf(cmd + 6, "%31s %15s %7s", name, kstr, extra) : 0;
    int ok = !strcmp(cmd, "enrol") || nf == 1;
    if (nf == 2) {                                         /* "enrol <name> <count>": count must be a plain integer */
        char *end;
        long v = strtol(kstr, &end, 10);
        ok = end != kstr && *end == 0 && v > 0 && v <= 1000;
        k = (int)v;
    }
    if (ok) {
        memset(&g_mach, 0, sizeof g_mach);
        snprintf(g_mach.name, sizeof g_mach.name, "%s", name);
        g_enrol_left = k < MIN_ENROL ? MIN_ENROL : (k > NZ_BANK_MAX ? NZ_BANK_MAX : k);
        g_enrol_next = g_written + g_ring_n;               /* first window holds only post-command audio */
        g_enrol_gen++;
        g_res.score = 0; g_res.enrolled = 0; g_res.state = "enrolling";   /* never pair a new name with an old score */
    } else if (!strcmp(cmd, "reset")) {
        memset(&g_mach, 0, sizeof g_mach);
        g_enrol_left = 0;
        g_enrol_gen++;
        g_res.score = 0; g_res.enrolled = 0; g_res.state = "not-enrolled";
    } else {
        pthread_mutex_unlock(&mu);
        return EINVAL;
    }
    pthread_mutex_unlock(&mu);
    _IO_SET_WRITE_NBYTES(ctp, _IO_WRITE_GET_NBYTES(msg));
    return EOK;
}

int main(int argc, char **argv) {
    int opt;
    while ((opt = getopt(argc, argv, "s:r:H:t")) != -1) {
        if (opt == 't') g_timing = 1;
        if (opt == 's') g_src = optarg;
        else if (opt == 'r') g_rate = atoi(optarg);
        else if (opt == 'H') g_hop = atoi(optarg);
    }
    if (g_rate < 8000 || g_rate > 192000 || g_hop < 1 || g_hop > 60) { fprintf(stderr, "nzeved: bad -r or -H\n"); return 1; }
    const char *ext = strrchr(g_src, '.');
    if (!(ext && !strcmp(ext, ".wav"))) verify_vsnd_format();   /* fixes g_rate before anything is sized */
    g_ring_n = (long)g_rate * WIN_S;
    g_ring = calloc((size_t)g_ring_n, sizeof(float));
    if (!g_ring) die("calloc");
    g_res.state = "warming-up";

    dispatch_t *dpp = dispatch_create();
    if (!dpp) die("dispatch_create");
    static resmgr_connect_funcs_t cf;
    static resmgr_io_funcs_t iof;
    static iofunc_attr_t attr;
    static iofunc_funcs_t ocbf = {.nfuncs = _IOFUNC_NFUNCS, .ocb_calloc = ocb_calloc, .ocb_free = ocb_free};
    static iofunc_mount_t mount;
    iofunc_func_init(_RESMGR_CONNECT_NFUNCS, &cf, _RESMGR_IO_NFUNCS, &iof);
    iof.read = io_read;
    iof.write = io_write;
    iof.unblock = io_unblock;
    iof.close_ocb = io_close;
    iofunc_attr_init(&attr, S_IFCHR | 0666, NULL, NULL);
    mount.funcs = &ocbf;
    attr.mount = &mount;
    if (resmgr_attach(dpp, NULL, "/dev/nzeve", _FTYPE_ANY, 0, &cf, &iof, &attr) == -1) die("resmgr_attach");

    pthread_t a, b;
    if (pthread_create(&a, NULL, capture, NULL) || pthread_create(&b, NULL, infer, NULL)) die("pthread_create");
    thread_pool_attr_t tpa;
    memset(&tpa, 0, sizeof tpa);
    tpa.handle = dpp;
    tpa.context_alloc = dispatch_context_alloc;
    tpa.block_func = dispatch_block;
    tpa.unblock_func = dispatch_unblock;
    tpa.handler_func = dispatch_handler;
    tpa.context_free = dispatch_context_free;
    tpa.lo_water = 2; tpa.hi_water = 4; tpa.increment = 1; tpa.maximum = 8;
    thread_pool_t *tp = thread_pool_create(&tpa, POOL_FLAG_EXIT_SELF);
    if (!tp) die("thread_pool_create");
    fprintf(stderr, "nzeved: listening to %s at %d Hz, scoring every %d s at /dev/nzeve (%d int8 weights, arena %d KiB)\n",
            g_src, g_rate, g_hop, NZ_PARAMS, NZ_ARENA_BYTES / 1024);
    thread_pool_start(tp);
    return 0;
}
