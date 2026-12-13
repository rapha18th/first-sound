/* io-vsnd: resource manager for the virtio-snd device on QNX 8.0.
 *   /dev/vsnd/pcm0p  write S16LE PCM to play
 *   /dev/vsnd/pcm0c  read S16LE PCM captured from the host
 *   /dev/vsnd/stats  read our own counters
 * Usage: io-vsnd [-r play_rate] [-c capture_rate] [-p period_ms] [-i instance] [-F n] [-R n] [-E n] [-A]
 *   -F n: test fault, stop notifying the device after n playback periods (simulates a dead host backend)
 * SPDX-License-Identifier: Apache-2.0 */
/* The thread pool passes dispatch contexts; this must precede <sys/iofunc.h> and <sys/dispatch.h>. */
#define THREAD_POOL_PARAM_T dispatch_context_t
#include <errno.h>
#include <signal.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/iofunc.h>
#include <sys/dispatch.h>
#include <sys/neutrino.h>
#include <sys/procmgr.h>

#include "vsnd.h"

static struct vsnd g;

/* Termination. No signal handler: work in a handler (a device reset, fprintf) races the running IRQ and worker
 * threads and is not async-signal-safe. Any death looks the same to the device: it keeps running, writing only
 * into our named DMA objects, which outlive the process. The next io-vsnd resets the device first and only then
 * reclaims them. (An immediate restart can still leave QEMU 8.2's capture silent; the cause is not established.) */
enum { NODE_PLAY, NODE_CAP, NODE_STATS };
typedef struct { iofunc_attr_t attr; int kind; } node_t;
static node_t nodes[3];

/* Stream ownership. An open with read or write access claims the stream (one owner, atomic, EBUSY
 * otherwise) but sends nothing to the device. The first read or write starts it, and the owner's close
 * stops it. stat(), ls -l and access() all arrive as opens; with this rule none of them touch the device. */
static int streams_with(const io_open_t *msg) { return (msg->connect.ioflag & (_IO_FLAG_RD | _IO_FLAG_WR)) != 0; }
/* Direction is enforced here, not only by the node mode: root bypasses mode bits. Playback takes
 * write-only opens, capture read-only opens; anything else with access bits is refused. */
static int access_ok(const node_t *n, const io_open_t *msg) {
    unsigned acc = msg->connect.ioflag & (_IO_FLAG_RD | _IO_FLAG_WR);
    if (!acc || n->kind == NODE_STATS) return n->kind != NODE_STATS || !(acc & _IO_FLAG_WR);
    return n->kind == NODE_PLAY ? acc == _IO_FLAG_WR : acc == _IO_FLAG_RD;
}
static iofunc_ocb_t *owner[2];   /* per stream index: play, capture. Accessed only through the helpers below. */
static iofunc_ocb_t *owner_get(int k) { return __atomic_load_n(&owner[k], __ATOMIC_ACQUIRE); }
static void owner_set(int k, iofunc_ocb_t *o) { __atomic_store_n(&owner[k], o, __ATOMIC_RELEASE); }

static struct stream *node_stream(const node_t *n) {
    if (n->kind == NODE_PLAY) return &g.st[g.play];
    if (n->kind == NODE_CAP) return &g.st[g.cap];
    return NULL;
}

static int io_open(resmgr_context_t *ctp, io_open_t *msg, RESMGR_HANDLE_T *h, void *extra) {
    (void)extra;
    node_t *n = (node_t *)h;
    if (n->kind == NODE_PLAY && g.play < 0) return ENODEV;
    if (n->kind == NODE_CAP && g.cap < 0) return ENODEV;
    if (!access_ok(n, msg)) return EACCES;
    int rc = iofunc_open(ctp, msg, &n->attr, NULL, NULL);
    if (rc != EOK) return rc;
    struct stream *st = n->kind != NODE_STATS && streams_with(msg) ? node_stream(n) : NULL;
    if (st && __sync_lock_test_and_set(&st->opened, 1)) return EBUSY;
    iofunc_ocb_t *ocb = calloc(1, sizeof *ocb);   /* freed by iofunc_close_ocb_default */
    if (!ocb) { if (st) __sync_lock_release(&st->opened); return ENOMEM; }
    rc = iofunc_ocb_attach(ctp, msg, ocb, &n->attr, NULL);
    if (rc != EOK) { free(ocb); if (st) __sync_lock_release(&st->opened); return rc; }
    if (st) owner_set(n->kind, ocb);
    return EOK;
}

static int io_close(resmgr_context_t *ctp, void *reserved, RESMGR_OCB_T *ocb) {
    node_t *n = (node_t *)ocb->attr;
    struct stream *st = node_stream(n);
    if (st && owner_get(n->kind) == ocb) {
        if (st->dir == DIR_OUTPUT) {   /* queue the tail, START if never started, let it play out (bounded) */
            vsnd_flush(&g, st);
            int ms = (int)(VSND_PERIODS * st->period_bytes * 1000ULL / (st->rate * st->channels * 2)) + 1000;
            if (vsnd_wait_drained(&g, st, ms)) fprintf(stderr, "vsnd: playback did not drain within %d ms\n", ms);
        }
        if (st->dir != DIR_INPUT || vsnd_capture_detach(&g, st)) vsnd_stop(&g, st);   /* capture keeps running unless failed */
        owner_set(n->kind, NULL);
        __sync_lock_release(&st->opened);
    }
    return iofunc_close_ocb_default(ctp, reserved, ocb);
}

/* Start on first data. vsnd_start serialises itself on the stream's lifecycle lock. */
static int ensure_running(struct stream *st) {
    return vsnd_start(&g, st) ? EIO : EOK;
}

/* A client blocked in our write() or read() got a signal: wake the server thread serving it. */
static int io_unblock(resmgr_context_t *ctp, io_pulse_t *msg, RESMGR_OCB_T *ocb) {
    node_t *n = (node_t *)ocb->attr;
    struct stream *st = node_stream(n);
    /* If the blocked request is one we are serving, our worker sends the one reply (partial count or
     * EINTR). Replying here as well would double-reply and let close() free the OCB under the worker. */
    if (st && owner_get(n->kind) == ocb && vsnd_unblock(&g, st, ctp->rcvid)) return _RESMGR_NOREPLY;
    return iofunc_unblock_default(ctp, msg, ocb);
}

static int io_write(resmgr_context_t *ctp, io_write_t *msg, RESMGR_OCB_T *ocb) {
    int st_ = iofunc_write_verify(ctp, msg, ocb, NULL);
    if (st_ != EOK) return st_;
    node_t *n = (node_t *)ocb->attr;
    if (n->kind != NODE_PLAY || owner_get(NODE_PLAY) != ocb) return EBADF;
    if ((st_ = ensure_running(&g.st[g.play])) != EOK) return st_;
    size_t nbytes = _IO_WRITE_GET_NBYTES(msg);
    uint8_t buf[8192];           /* per call */
    size_t done = 0;
    int err = EOK;
    struct stream *st = &g.st[g.play];
    pthread_mutex_lock(&st->io);         /* threads sharing one fd: one write at a time, in order */
    vsnd_io_begin(&g, st, ctp->rcvid);   /* an unblock pulse for this rcvid now wakes us; we reply once */
    while (done < nbytes) {
        size_t chunk = nbytes - done < sizeof buf ? nbytes - done : sizeof buf;
        ssize_t got = resmgr_msgget(ctp, buf, chunk, sizeof(msg->i) + done);
        if (got < 0) { err = errno; break; }
        if ((size_t)got != chunk) { err = EFAULT; break; }   /* short read of the client buffer: never play stack bytes */
        long w = vsnd_write(&g, st, buf, chunk);
        if (w == VSND_EINTR) { if (!done) err = EINTR; break; }
        if (w < 0) { err = EIO; break; }   /* device refused: whatever was queued is gone */
        done += (size_t)w;
        if ((size_t)w < chunk) break;   /* stream stopped or unblocked mid-chunk: report what was taken */
    }
    vsnd_io_end(&g, st);
    pthread_mutex_unlock(&st->io);
    if (err != EOK) return err;
    if (done == 0 && nbytes > 0) return EIO;   /* nothing queued: report it, never a silent 0 */
    _IO_SET_WRITE_NBYTES(ctp, done);
    return EOK;
}

static int io_read(resmgr_context_t *ctp, io_read_t *msg, RESMGR_OCB_T *ocb) {
    int st_ = iofunc_read_verify(ctp, msg, ocb, NULL);
    if (st_ != EOK) return st_;
    node_t *n = (node_t *)ocb->attr;
    uint8_t buf[8192];           /* per call, as in io_write */
    size_t want = _IO_READ_GET_NBYTES(msg);
    if (want > sizeof buf) want = sizeof buf;   /* stats only; capture serves the whole request below */
    if (n->kind == NODE_STATS) {
        char text[2048];
        int len = vsnd_stats(&g, text, sizeof text);
        if (ocb->offset >= len) { _IO_SET_READ_NBYTES(ctp, 0); return EOK; }
        size_t take = (size_t)(len - ocb->offset) < want ? (size_t)(len - ocb->offset) : want;
        if (resmgr_msgwrite(ctp, text + ocb->offset, take, 0) == -1) return errno;
        ocb->offset += take;
        _IO_SET_READ_NBYTES(ctp, take);
        return EOK;
    }
    if (n->kind != NODE_CAP || owner_get(NODE_CAP) != ocb) return EBADF;
    /* The whole request is served, in 8 KB chunks, like io_write: a large read really blocks, and a signal
     * really has to wake it (the reply then carries what was read, or EINTR with nothing). */
    struct stream *st = &g.st[g.cap];
    size_t total = _IO_READ_GET_NBYTES(msg), done = 0;
    int err = EOK;
    pthread_mutex_lock(&st->io);
    if (vsnd_capture_attach(&g, st)) { pthread_mutex_unlock(&st->io); return EIO; }   /* idempotent: fresh audio on first read */
    vsnd_io_begin(&g, st, ctp->rcvid);
    while (done < total) {
        size_t chunk = total - done < sizeof buf ? total - done : sizeof buf;
        long r = vsnd_read(&g, st, buf, chunk);
        if (r == VSND_RECOVER) {   /* the stream went silent: one stop/start cycle, then keep reading */
            if (vsnd_capture_recover(&g, st)) { if (!done) err = EIO; break; }
            continue;
        }
        if (r == VSND_EINTR) { if (!done) err = EINTR; break; }
        if (r < 0) { if (!done) err = EIO; break; }
        if (r == 0) break;
        if (resmgr_msgwrite(ctp, buf, (size_t)r, done) == -1) { err = errno; break; }
        done += (size_t)r;
        if ((size_t)r < chunk) break;   /* stream stopped or unblocked mid-chunk: reply with what was read */
    }
    vsnd_io_end(&g, st);
    pthread_mutex_unlock(&st->io);
    if (err != EOK) return err;
    _IO_SET_READ_NBYTES(ctp, done);
    return EOK;
}

int main(int argc, char **argv) {
    uint32_t prate = 48000, crate = 16000, pms = 20;
    int inst = 0, opt;
    while ((opt = getopt(argc, argv, "r:c:p:i:F:R:E:A")) != -1) {
        if (opt == 'r') prate = (uint32_t)atoi(optarg);
        else if (opt == 'c') crate = (uint32_t)atoi(optarg);
        else if (opt == 'p') pms = (uint32_t)atoi(optarg);
        else if (opt == 'i') inst = atoi(optarg);
        else if (opt == 'A') { dma_set_anon(1); fprintf(stderr, "vsnd: TEST: anonymous DMA memory (freed at process death)\n"); }
        else if (opt == 'E') { vsnd_set_fault_rx_err_every(atol(optarg)); fprintf(stderr, "vsnd: TEST FAULT: every %ldth RX period fails\n", atol(optarg)); }
        else if (opt == 'R') { vsnd_set_fault_rx_after(atol(optarg)); fprintf(stderr, "vsnd: TEST FAULT: RX notifications stop after %ld periods\n", atol(optarg)); }
        else if (opt == 'F') { vsnd_set_fault_tx_after(atol(optarg)); fprintf(stderr, "vsnd: TEST FAULT: TX notifications stop after %ld periods\n", atol(optarg)); }
    }
    if (ThreadCtl(_NTO_TCTL_IO, 0) == -1) { perror("ThreadCtl"); return 1; }
    if (access("/dev/vsnd/stats", F_OK) == 0) {   /* two drivers on one device corrupt each other's rings */
        fprintf(stderr, "vsnd: another io-vsnd is running (/dev/vsnd exists); refusing to start\n");
        return 1;
    }
    if (vsnd_init(&g, inst, prate, crate, pms)) { fprintf(stderr, "vsnd: init failed\n"); return 1; }
    pthread_t irq;
    if (pthread_create(&irq, NULL, vsnd_irq_thread, &g)) { fprintf(stderr, "vsnd: irq thread failed\n"); return 1; }
    /* An attached interrupt that never fires would leave the irq thread asleep in InterruptWait and
     * every completion stranded. Refuse to start rather than run half-alive. Polling mode (attach
     * failed) is reported by the self-test and is allowed. */
    if (vsnd_irq_selftest(&g) && g.irq_state == IRQ_ATTACHED) {
        fprintf(stderr, "vsnd: interrupt attached but self-test saw no interrupt; refusing to start\n");
        return 1;
    }

    dispatch_t *dpp = dispatch_create();
    if (!dpp) { perror("dispatch_create"); return 1; }
    static resmgr_connect_funcs_t cf;
    static resmgr_io_funcs_t iof;
    iofunc_func_init(_RESMGR_CONNECT_NFUNCS, &cf, _RESMGR_IO_NFUNCS, &iof);
    cf.open = io_open;
    iof.read = io_read;
    iof.write = io_write;
    iof.close_ocb = io_close;
    iof.unblock = io_unblock;
    const char *paths[3] = {"/dev/vsnd/pcm0p", "/dev/vsnd/pcm0c", "/dev/vsnd/stats"};
    const int modes[3] = {S_IFCHR | 0222, S_IFCHR | 0444, S_IFCHR | 0444};
    for (int i = 0; i < 3; i++) {
        iofunc_attr_init(&nodes[i].attr, (mode_t)modes[i], NULL, NULL);
        nodes[i].kind = i;
        if (resmgr_attach(dpp, NULL, paths[i], _FTYPE_ANY, 0, &cf, &iof, &nodes[i].attr) == -1) {
            perror("resmgr_attach");
            return 1;
        }
    }
    /* thread pool: a blocked writer or reader must not stall stats or the other stream */
    thread_pool_attr_t tpa = {0};
    tpa.handle = dpp;
    tpa.context_alloc = dispatch_context_alloc;
    tpa.block_func = dispatch_block;
    tpa.unblock_func = dispatch_unblock;
    tpa.handler_func = dispatch_handler;
    tpa.context_free = dispatch_context_free;
    tpa.lo_water = 2;
    tpa.hi_water = 4;
    tpa.increment = 1;
    tpa.maximum = 6;
    thread_pool_t *tp = thread_pool_create(&tpa, POOL_FLAG_EXIT_SELF);
    if (!tp) { perror("thread_pool_create"); return 1; }
    fprintf(stderr, "vsnd: ready at /dev/vsnd\n");
    procmgr_daemon(EXIT_SUCCESS, PROCMGR_DAEMON_NOCLOSE | PROCMGR_DAEMON_NODEVNULL);
    thread_pool_start(tp);
    return 0;
}
