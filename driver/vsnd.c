/* virtio-snd core: discovery, PCM lifecycle, period rings, interrupt path. SPDX-License-Identifier: Apache-2.0 */
#include "vsnd.h"

#include <errno.h>
#include <sched.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <sys/neutrino.h>
#include <sys/siginfo.h>
#include <time.h>

#define LOG(...) fprintf(stderr, "vsnd: " __VA_ARGS__)

/* Fault injection for tests (io-vsnd -F n): after n playback periods, stop notifying the device.
 * The device then never sees new audio, which is what a dead host audio backend looks like from
 * the guest. -1 (default) disables it. */
static long g_fault_tx_after = -1, g_fault_rx_after = -1;
static long g_tx_kicks, g_rx_kicks;
static long g_fault_rx_err_every = 0, g_rx_done;   /* -E n: treat every nth RX completion as failed */
void vsnd_set_fault_rx_err_every(long n) { g_fault_rx_err_every = n; }
void vsnd_set_fault_tx_after(long n) { g_fault_tx_after = n; }
void vsnd_set_fault_rx_after(long n) { g_fault_rx_after = n; }

static int drain(struct vsnd *s);   /* pops every completed buffer; caller holds mu */

/* Capture buffers are filled with this pattern before they go to the device. A completion whose whole audio
 * area still holds it was never written: delivering it would hand the reader audio from 8 periods ago. */
static int poison_is(const uint8_t *a, uint32_t n) {
    for (uint32_t i = 0; i + 4 <= n; i += 4)
        if (a[i] != 0xA5 || a[i + 1] != 0x7E || a[i + 2] != 0x5A || a[i + 3] != 0x81) return 0;
    return n >= 4;
}
static void poison_fill(uint8_t *a, uint32_t n) {
    for (uint32_t i = 0; i + 4 <= n; i += 4) { a[i] = 0xA5; a[i + 1] = 0x7E; a[i + 2] = 0x5A; a[i + 3] = 0x81; }
}

static uint64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ULL + (uint64_t)t.tv_nsec;
}

/* Synchronous control request: out = request, in = response.
 * Control has its own lock (ctl_mu) and its own queue, so it never holds mu, the lock the FIFO irq
 * thread takes to drain TX and RX. No busy spin: the waiter sleeps on ctl_cv, woken by the irq thread
 * or by a 1 ms timeout. A timeout leaves the request owned by the device, so the control path is
 * declared dead rather than risk a later command consuming a stale reply. */
#define CTL_HALF 2048u
static int ctl(struct vsnd *s, const void *req, uint32_t rlen, void *resp, uint32_t plen) {
    if (rlen == 0 || rlen > CTL_HALF || plen < sizeof(struct snd_hdr) || plen > CTL_HALF) {
        LOG("control request sizes out of range (%u, %u)\n", rlen, plen);
        return -1;
    }
    pthread_mutex_lock(&s->ctl_mu);
    if (s->ctl_dead) { pthread_mutex_unlock(&s->ctl_mu); return -1; }
    uint8_t *base = s->ctl.va;
    memcpy(base, req, rlen);
    memset(base + CTL_HALF, 0, plen);
    struct dma b[2] = {{base, s->ctl.pa, rlen}, {base + CTL_HALF, s->ctl.pa + CTL_HALF, plen}};
    uint32_t lens[2] = {rlen, plen};
    int wr[2] = {0, 1};
    if (vq_add(&s->q[VQ_CTL], b, lens, wr, 2, base) < 0) { pthread_mutex_unlock(&s->ctl_mu); return -1; }
    vq_kick(&s->q[VQ_CTL]);
    struct timespec dl;
    clock_gettime(CLOCK_MONOTONIC, &dl);
    dl.tv_sec += 2;
    uint32_t got = 0;
    for (;;) {
        void *c = vq_pop(&s->q[VQ_CTL], &got);
        if (c == base) break;
        if (c) { LOG("control: unexpected completion cookie\n"); __atomic_store_n(&s->ctl_dead, 1, __ATOMIC_RELEASE); pthread_mutex_unlock(&s->ctl_mu); return -1; }
        struct timespec now, w;
        clock_gettime(CLOCK_MONOTONIC, &now);
        if (now.tv_sec > dl.tv_sec || (now.tv_sec == dl.tv_sec && now.tv_nsec >= dl.tv_nsec)) {
            __atomic_store_n(&s->ctl_dead, 1, __ATOMIC_RELEASE);
            pthread_mutex_unlock(&s->ctl_mu);
            LOG("control timeout: control path disabled until restart\n");
            return -1;
        }
        w = now;
        w.tv_nsec += 1000000; if (w.tv_nsec >= 1000000000) { w.tv_sec++; w.tv_nsec -= 1000000000; }
        pthread_cond_timedwait(&s->ctl_cv, &s->ctl_mu, &w);
    }
    if (got < sizeof(struct snd_hdr) || got > plen) {
        pthread_mutex_unlock(&s->ctl_mu);
        LOG("control reply length %u (expected %u..%u)\n", got, (unsigned)sizeof(struct snd_hdr), plen);
        return -1;
    }
    memcpy(resp, base + CTL_HALF, plen);
    s->ctl_last_len = got;
    pthread_mutex_unlock(&s->ctl_mu);
    uint32_t code;
    memcpy(&code, resp, sizeof code);
    return code == S_OK ? 0 : -1;
}

/* Device config (spec 2.5.1, 4.1.3.1): 32-bit reads only, retried until config_generation is stable. */
static int read_devcfg(struct vsnd *s) {
    if (s->dev.devcfg_len < sizeof s->cfg) { LOG("device cfg cap too short (%u)\n", s->dev.devcfg_len); return -1; }
    const volatile uint32_t *r = (const volatile uint32_t *)s->dev.devcfg;
    for (int tries = 0; tries < 16; tries++) {
        uint8_t g0 = s->dev.common->config_generation;
        uint32_t j = r[0], st = r[1], cm = r[2];
        if (s->dev.common->config_generation == g0) {
            s->cfg.jacks = j; s->cfg.streams = st; s->cfg.chmaps = cm;
            LOG("device config read at generation %u\n", g0);
            return 0;
        }
    }
    LOG("config_generation never settled\n");
    return -1;
}

static int rate_index(uint64_t mask, uint32_t want) {
    int best = -1;
    for (int i = 0; i < (int)(sizeof vsnd_rates / sizeof vsnd_rates[0]); i++) {
        if (!(mask & (1ULL << i))) continue;
        if (vsnd_rates[i] == want) return i;
        if (best < 0) best = i;
    }
    return best;
}

static int set_params(struct vsnd *s, struct stream *st, uint32_t want_rate, uint32_t period_ms) {
    int ri = rate_index(st->info.rates, want_rate);
    if (ri < 0 || !(st->info.formats & (1ULL << FMT_S16))) { LOG("stream %d: no S16 or no rate\n", st->id); return -1; }
    st->rate = vsnd_rates[ri];
    st->channels = st->info.ch_min <= 1 && st->info.ch_max >= 1 ? 1 : st->info.ch_min;
    uint64_t pb = ((uint64_t)st->rate * period_ms / 1000) * st->channels * 2;
    st->period_bytes = pb > (1u << 21) ? 0 : (uint32_t)pb;
    if (st->period_bytes == 0) {
        LOG("stream %d: period of %u ms gives %u bytes, out of range\n", st->id, period_ms, st->period_bytes);
        return -1;
    }
    struct snd_set_params p = {0};
    p.p.h.code = R_PCM_SET_PARAMS;
    p.p.stream_id = (uint32_t)st->id;
    p.buffer_bytes = st->period_bytes * VSND_PERIODS;
    p.period_bytes = st->period_bytes;
    p.channels = (uint8_t)st->channels;
    p.format = FMT_S16;
    p.rate = (uint8_t)ri;
    struct snd_hdr r;
    if (ctl(s, &p, sizeof p, &r, sizeof r)) { LOG("SET_PARAMS refused (stream %d)\n", st->id); return -1; }
    for (int k = 0; k < VSND_PERIODS; k++) {
        if (dma_alloc(&st->per[k].mem, sizeof(struct snd_xfer) + st->period_bytes + sizeof(struct snd_status))) return -1;
        ((struct snd_xfer *)st->per[k].mem.va)->stream_id = (uint32_t)st->id;
    }
    LOG("stream %d %s: %u Hz, %u ch, S16, period %u bytes x %d\n", st->id,
        st->dir == DIR_OUTPUT ? "playback" : "capture", st->rate, st->channels, st->period_bytes, VSND_PERIODS);
    return 0;
}

static int pcm_cmd(struct vsnd *s, struct stream *st, uint32_t code) {
    struct snd_pcm_hdr h = {{code}, (uint32_t)st->id};
    struct snd_hdr r;
    return ctl(s, &h, sizeof h, &r, sizeof r);
}

/* Queue one period. Caller holds s->mu. */
static int queue_period(struct vsnd *s, struct stream *st, int k) {
    struct period *p = &st->per[k];
    uint8_t *va = p->mem.va;
    uint64_t pa = p->mem.pa;
    const uint32_t xo = sizeof(struct snd_xfer), so = xo + st->period_bytes;
    memset(va + so, 0, sizeof(struct snd_status));   /* 0 is not S_OK: a status the device never wrote fails */
    if (st->dir == DIR_INPUT) poison_fill(va + xo, st->period_bytes);
    struct dma b[3] = {{va, pa, xo}, {va + xo, pa + xo, st->period_bytes}, {va + so, pa + so, sizeof(struct snd_status)}};
    uint32_t lens[3] = {xo, st->dir == DIR_OUTPUT ? p->bytes : st->period_bytes, sizeof(struct snd_status)};
    int wr[3] = {0, st->dir == DIR_INPUT, 1};
    struct vq *q = &s->q[st->dir == DIR_OUTPUT ? VQ_TX : VQ_RX];
    if (vq_add(q, b, lens, wr, 3, p) < 0) return -1;
    p->busy = 1;
    if (st->dir == DIR_OUTPUT && g_fault_tx_after >= 0 && g_tx_kicks >= g_fault_tx_after) return 0;   /* injected fault */
    if (st->dir == DIR_INPUT && g_fault_rx_after >= 0 && g_rx_kicks >= g_fault_rx_after) return 0;    /* injected fault */
    if (st->dir == DIR_OUTPUT) g_tx_kicks++;
    else g_rx_kicks++;
    vq_kick(q);
    return 0;
}

static void queue_events(struct vsnd *s) {
    for (int i = 0; i < 16; i++) {
        struct dma b = {(uint8_t *)s->evt.va + i * 16, s->evt.pa + i * 16, sizeof(struct snd_event)};
        uint32_t len = sizeof(struct snd_event);
        int wr = 1;
        vq_add(&s->q[VQ_EVT], &b, &len, &wr, 1, b.va);
    }
    vq_kick(&s->q[VQ_EVT]);
}

int vsnd_init(struct vsnd *s, int instance, uint32_t play_rate, uint32_t cap_rate, uint32_t period_ms) {
    memset(s, 0, sizeof *s);
    pthread_mutex_init(&s->mu, NULL);
    pthread_mutex_init(&s->ctl_mu, NULL);
    for (int i = 0; i < VSND_MAX_STREAMS; i++) { pthread_mutex_init(&s->st[i].life, NULL); pthread_mutex_init(&s->st[i].io, NULL); }
    pthread_condattr_t ca;
    pthread_condattr_init(&ca);
    pthread_condattr_setclock(&ca, CLOCK_MONOTONIC);   /* timed waits in vsnd_stop use the monotonic clock */
    pthread_cond_init(&s->cv, &ca);
    pthread_cond_init(&s->ctl_cv, &ca);
    pthread_condattr_destroy(&ca);
    s->play = s->cap = -1;
    s->irq_id = -1;
    s->irq_state = IRQ_PENDING;
    if (vdev_probe(&s->dev, instance)) return -1;
    uint64_t f;
    if (vdev_negotiate(&s->dev, 0, &f)) return -1;   /* resets the device: no DMA from here on */
    dma_reclaim();
    for (int i = 0; i < 4; i++)
        if (vq_setup(&s->dev, &s->q[i], i)) { LOG("queue %d setup failed\n", i); return -1; }
    if (dma_alloc(&s->ctl, 4096) || dma_alloc(&s->evt, 4096)) return -1;
    if (vdev_driver_ok(&s->dev)) return -1;
    if (read_devcfg(s)) return -1;
    LOG("device config: %u jacks, %u streams, %u chmaps; features %#llx\n",
        s->cfg.jacks, s->cfg.streams, s->cfg.chmaps, (unsigned long long)f);
    queue_events(s);

    s->nst = (int)(s->cfg.streams < VSND_MAX_STREAMS ? s->cfg.streams : VSND_MAX_STREAMS);
    struct snd_query q = {{R_PCM_INFO}, 0, (uint32_t)s->nst, sizeof(struct snd_pcm_info)};
    /* The wire reply is a 4-byte header followed directly by the info array. A C struct would pad
     * the array to 8-byte alignment (pcm_info holds u64s) and read every field 4 bytes late. */
    _Static_assert(sizeof(struct snd_pcm_info) == 32, "virtio_snd_pcm_info is 32 bytes on the wire");
    uint8_t resp[sizeof(struct snd_hdr) + VSND_MAX_STREAMS * sizeof(struct snd_pcm_info)];
    if (ctl(s, &q, sizeof q, resp, sizeof(struct snd_hdr) + s->nst * sizeof(struct snd_pcm_info))) {
        LOG("PCM_INFO failed\n");
        return -1;
    }
    {   /* Raw reply, logged so the wire bytes can be checked against the parsed fields. */
        char hex[3 * sizeof resp + 1];
        uint32_t n = (uint32_t)(sizeof(struct snd_hdr) + s->nst * sizeof(struct snd_pcm_info)), o = 0;
        for (uint32_t k = 0; k < n; k++) o += (uint32_t)snprintf(hex + o, sizeof hex - o, "%02x%s", resp[k], (k % 4 == 3) ? " " : "");
        /* QEMU 8.2 reports a used length of 4 (header only) for PCM_INFO although it fills the array,
         * so the payload is validated field by field below instead of trusting the used length. */
        LOG("PCM_INFO used len %u, expected %u; reply: %s\n", s->ctl_last_len, n, hex);
    }
    for (int i = 0; i < s->nst; i++) {
        struct stream *st = &s->st[i];
        st->id = i;
        memcpy(&st->info, resp + sizeof(struct snd_hdr) + i * sizeof(struct snd_pcm_info), sizeof st->info);
        st->dir = st->info.direction;
        if ((st->dir != DIR_OUTPUT && st->dir != DIR_INPUT) || st->info.ch_min == 0 || st->info.ch_min > st->info.ch_max ||
            !st->info.formats || !st->info.rates || (st->info.formats >> 25) || (st->info.rates >> 14)) {
            LOG("stream %d: PCM_INFO payload fails validation\n", i);
            return -1;
        }
        LOG("stream %d: %s, ch %u..%u, formats %#llx, rates %#llx\n", i, st->dir == DIR_OUTPUT ? "output" : "input",
            st->info.ch_min, st->info.ch_max, (unsigned long long)st->info.formats, (unsigned long long)st->info.rates);
        if (st->dir == DIR_OUTPUT && s->play < 0) s->play = i;
        if (st->dir == DIR_INPUT && s->cap < 0) s->cap = i;
    }
    if (s->play >= 0 && set_params(s, &s->st[s->play], play_rate, period_ms)) return -1;
    if (s->cap >= 0 && set_params(s, &s->st[s->cap], cap_rate, period_ms)) return -1;
    return 0;
}

/* Stream lifecycle. Each stream has its own lifecycle lock (st->life), always taken before mu and
 * never while holding mu. Every PREPARE, START, STOP and RELEASE for a stream runs under it, so a
 * START from the write path can never interleave with close's flush, STOP or RELEASE.
 *
 * Capture: PREPARE, START, then queue every period for the device to fill.
 * Playback: PREPARE and arm. Periods queue as the writer fills them, and START goes out once
 * VSND_PREFILL periods are queued (or at flush), so the device never starts on an empty queue. */
int vsnd_start(struct vsnd *s, struct stream *st) {
    pthread_mutex_lock(&st->life);
    if (st->running || st->armed) { pthread_mutex_unlock(&st->life); return 0; }
    if (st->failed) { pthread_mutex_unlock(&st->life); return -1; }   /* sticky until the owner closes */
    pthread_mutex_lock(&s->mu);
    drain(s);
    int held = 0;
    for (int k = 0; k < VSND_PERIODS; k++) held += st->per[k].busy;
    pthread_mutex_unlock(&s->mu);
    if (held) {   /* the device never returned these after RELEASE: reusing them would corrupt DMA */
        LOG("stream %d: device still holds %d periods, refusing to restart\n", st->id, held);
        pthread_mutex_unlock(&st->life);
        return -1;
    }
    if (pcm_cmd(s, st, R_PCM_PREPARE)) { pthread_mutex_unlock(&st->life); return -1; }
    pthread_mutex_lock(&s->mu);
    st->next = 0;
    st->rhead = st->rcount = 0;
    st->fill = 0;
    st->draining = 0;
    st->err_run = 0;
    for (int k = 0; k < VSND_PERIODS; k++) { st->per[k].busy = st->per[k].filled = 0; st->per[k].rpos = 0; }
    if (st->dir == DIR_OUTPUT) {
        st->armed = 1;
        pthread_mutex_unlock(&s->mu);
        pthread_mutex_unlock(&st->life);
        return 0;
    }
    st->running = 1;   /* before START: a completion that lands first is still counted */
    pthread_mutex_unlock(&s->mu);
    if (pcm_cmd(s, st, R_PCM_START)) {
        pthread_mutex_lock(&s->mu);
        st->running = 0;
        pthread_mutex_unlock(&s->mu);
        pcm_cmd(s, st, R_PCM_RELEASE);
        pthread_mutex_unlock(&st->life);
        return -1;
    }
    pthread_mutex_lock(&s->mu);
    st->starts++;
    st->start_ns = st->last_progress_ns = now_ns();
    st->got_first = 0;
    /* At first open the burst is audio from before anyone listened: drop it. After a stall recovery the burst
     * is the audio QEMU held while the stream stalled: dropping it cost 1.42 s of a live feed (2026-12-09). */
    st->warm = !st->keep_backlog;
    st->keep_backlog = 0;
    st->warm_last_ns = st->start_ns;
    st->stale_base = st->stale;
    for (int k = 0; k < VSND_PERIODS; k++)
        if (queue_period(s, st, k) < 0) { st->failed = 1; pthread_cond_broadcast(&s->cv); break; }
    int failed = st->failed;
    pthread_mutex_unlock(&s->mu);
    pthread_mutex_unlock(&st->life);
    return failed ? -1 : 0;
}

/* STOP (if started), RELEASE, then wait (bounded) for the device to hand every period back.
 * Caller holds st->life, not mu. */
static int release_and_wait(struct vsnd *s, struct stream *st) {
    pthread_mutex_lock(&s->mu);
    int was_running = st->running;
    st->running = 0;
    st->armed = 0;
    pthread_cond_broadcast(&s->cv);   /* writers waiting for a free period give up */
    pthread_mutex_unlock(&s->mu);
    int rc = was_running ? pcm_cmd(s, st, R_PCM_STOP) : 0;
    rc |= pcm_cmd(s, st, R_PCM_RELEASE);
    struct timespec dl;
    clock_gettime(CLOCK_MONOTONIC, &dl);
    dl.tv_nsec += 500000000; if (dl.tv_nsec >= 1000000000) { dl.tv_sec++; dl.tv_nsec -= 1000000000; }
    pthread_mutex_lock(&s->mu);
    for (;;) {
        int busy = 0;
        for (int k = 0; k < VSND_PERIODS; k++) busy += st->per[k].busy;
        if (!busy) break;
        if (pthread_cond_timedwait(&s->cv, &s->mu, &dl) == ETIMEDOUT) {   /* cv uses CLOCK_MONOTONIC */
            LOG("stream %d: %d periods still with the device after release\n", st->id, busy);
            rc = -1;
            break;
        }
    }
    st->fill = 0;
    pthread_mutex_unlock(&s->mu);
    return rc;
}

int vsnd_stop(struct vsnd *s, struct stream *st) {
    pthread_mutex_lock(&st->life);
    int rc = (st->running || st->armed) ? release_and_wait(s, st) : 0;
    pthread_mutex_lock(&s->mu);
    st->failed = 0;   /* the owner closed: the next open starts clean */
    st->reader = 0;   /* also on the failure path, where close stops instead of detaching */
    pthread_mutex_unlock(&s->mu);
    pthread_mutex_unlock(&st->life);
    return rc;
}

/* Playback START. Caller holds st->life, not mu, and has set armed = 2 under mu.
 * running is set before START so a completion that lands first still counts as eos or underrun.
 * If START fails the stream is released and marked failed: writers get EIO, nothing waits forever. */
static int play_go_locked(struct vsnd *s, struct stream *st) {
    pthread_mutex_lock(&s->mu);
    if (st->armed != 2) { pthread_mutex_unlock(&s->mu); return 0; }   /* already started, or stopped meanwhile */
    st->armed = 0;
    st->running = 1;
    st->got_first = 0;
    st->start_ns = st->last_progress_ns = now_ns();
    pthread_mutex_unlock(&s->mu);
    if (pcm_cmd(s, st, R_PCM_START)) {
        LOG("stream %d: START refused, releasing\n", st->id);
        pthread_mutex_lock(&s->mu);
        st->failed = 1;
        st->running = 0;   /* never started: release_and_wait sends RELEASE only, no STOP */
        pthread_mutex_unlock(&s->mu);
        release_and_wait(s, st);
        return -1;
    }
    pthread_mutex_lock(&s->mu);
    st->starts++;
    st->last_progress_ns = now_ns();
    pthread_mutex_unlock(&s->mu);
    return 0;
}

/* Capture completion order. The device completes buffers in the order we queue them, and we requeue in
 * whatever order periods free up, so slot order means nothing. Completed indices go into a FIFO in the order
 * they arrive, and readers take from its head: audio is delivered in completion order, always. */
static void ready_push(struct stream *st, int k) {
    st->ready[(st->rhead + st->rcount) % VSND_PERIODS] = k;
    st->rcount++;
}
static int ready_pop(struct stream *st) {
    int k = st->ready[st->rhead];
    st->rhead = (st->rhead + 1) % VSND_PERIODS;
    st->rcount--;
    return k;
}
/* Hand a capture period back to the device. Caller holds mu. */
static void cap_requeue(struct vsnd *s, struct stream *st, int k) {
    if (st->failed) return;
    int busy = 0;
    for (int j = 0; j < VSND_PERIODS; j++) busy += st->per[j].busy;
    if (busy == 0) st->last_progress_ns = now_ns();   /* the queue was empty: the reader was late, not the device */
    st->per[k].filled = 0;
    st->per[k].rpos = 0;
    if (queue_period(s, st, k) < 0) { st->failed = 1; pthread_cond_broadcast(&s->cv); }
}

static int queued(const struct stream *st) {
    int q = 0;
    for (int k = 0; k < VSND_PERIODS; k++) q += st->per[k].busy;
    return q;
}

static int live(const struct stream *st) { return (st->running || st->armed) && !st->failed; }

/* Playback write. Bytes accumulate in the current period; only whole periods go to the device, so
 * every TX buffer is exactly period_bytes however the client sizes its writes. Blocks while all
 * periods are with the device. Returns bytes accepted; with none accepted, VSND_EINTR when the
 * client was unblocked by a signal, or -1 on a device error. */
long vsnd_write(struct vsnd *s, struct stream *st, const uint8_t *buf, size_t n) {
    size_t done = 0;
    int intr = 0;
    pthread_mutex_lock(&s->mu);
    st->draining = 0;
    while (done < n && live(st)) {
        struct period *p = &st->per[st->next];
        while (p->busy && live(st) && !st->unblock) {
            struct timespec dl;
            clock_gettime(CLOCK_MONOTONIC, &dl);
            dl.tv_nsec += 100000000; if (dl.tv_nsec >= 1000000000) { dl.tv_sec++; dl.tv_nsec -= 1000000000; }
            pthread_cond_timedwait(&s->cv, &s->mu, &dl);
            if (p->busy && st->running && now_ns() - st->last_progress_ns > VSND_STALL_MS * 1000000ULL) {
                /* The device has taken nothing for VSND_STALL_MS with a full queue (for example, the host audio
                 * backend died). Fail the stream rather than block the client forever. */
                st->stalls++;
                st->failed = 1;
                pthread_cond_broadcast(&s->cv);
                LOG("stream %d: no TX completion for %d ms, stream failed (stall)\n", st->id, VSND_STALL_MS);
                break;
            }
        }
        if (st->failed) { pthread_mutex_unlock(&s->mu); return -1; }
        if (st->unblock) { intr = 1; break; }
        if (p->busy || !live(st)) break;
        uint32_t take = (uint32_t)((n - done) < st->period_bytes - st->fill ? (n - done) : st->period_bytes - st->fill);
        memcpy((uint8_t *)p->mem.va + sizeof(struct snd_xfer) + st->fill, buf + done, take);
        st->fill += take;
        done += take;
        if (st->fill < st->period_bytes) continue;
        p->bytes = st->period_bytes;
        if (st->running && queued(st) == 0) st->last_progress_ns = now_ns();   /* the writer was late, not the device */
        if (queue_period(s, st, st->next) < 0) { st->tx_errors++; break; }
        st->next = (st->next + 1) % VSND_PERIODS;
        st->fill = 0;
        if (st->armed == 1 && queued(st) >= VSND_PREFILL) {
            st->armed = 2;   /* claimed: exactly one START goes out */
            pthread_mutex_unlock(&s->mu);
            pthread_mutex_lock(&st->life);
            int rc = play_go_locked(s, st);
            pthread_mutex_unlock(&st->life);
            pthread_mutex_lock(&s->mu);
            if (rc) { pthread_mutex_unlock(&s->mu); return -1; }   /* RELEASE discarded what was queued */
        }
    }
    pthread_mutex_unlock(&s->mu);
    if (done || n == 0) return (long)done;
    return intr ? VSND_EINTR : -1;
}

void vsnd_io_begin(struct vsnd *s, struct stream *st, int rcvid) {
    pthread_mutex_lock(&s->mu);
    st->active_rcvid = rcvid;
    st->unblock = 0;
    pthread_mutex_unlock(&s->mu);
}

void vsnd_io_end(struct vsnd *s, struct stream *st) {
    pthread_mutex_lock(&s->mu);
    st->active_rcvid = 0;
    st->unblock = 0;
    pthread_mutex_unlock(&s->mu);
}

int vsnd_unblock(struct vsnd *s, struct stream *st, int rcvid) {
    pthread_mutex_lock(&s->mu);
    int ours = st->active_rcvid != 0 && st->active_rcvid == rcvid;
    if (ours) {
        st->unblock = 1;
        st->unblocks++;
        pthread_cond_broadcast(&s->cv);
    }
    pthread_mutex_unlock(&s->mu);
    return ours;
}

int vsnd_flush(struct vsnd *s, struct stream *st) {
    pthread_mutex_lock(&st->life);
    pthread_mutex_lock(&s->mu);
    if (!live(st)) { pthread_mutex_unlock(&s->mu); pthread_mutex_unlock(&st->life); return 0; }
    if (st->fill) {
        struct period *p = &st->per[st->next];
        struct timespec dl;
        clock_gettime(CLOCK_MONOTONIC, &dl);
        dl.tv_sec += 1;
        while (p->busy && live(st))
            if (pthread_cond_timedwait(&s->cv, &s->mu, &dl) == ETIMEDOUT) break;
        if (!p->busy && live(st)) {
            memset((uint8_t *)p->mem.va + sizeof(struct snd_xfer) + st->fill, 0, st->period_bytes - st->fill);
            st->pad_bytes += st->period_bytes - st->fill;
            p->bytes = st->period_bytes;
            if (queue_period(s, st, st->next) == 0) st->next = (st->next + 1) % VSND_PERIODS;
            else st->tx_errors++;
        } else {
            LOG("stream %d: tail of %u bytes dropped, no free period within 1 s\n", st->id, st->fill);
        }
        st->fill = 0;
    }
    st->draining = 1;
    /* armed 1: never started. armed 2: a writer claimed START but waits for st->life, which we hold;
     * we send it, and the writer then finds armed 0 and does nothing. */
    int go = st->armed && queued(st) > 0;
    if (go) st->armed = 2;
    pthread_mutex_unlock(&s->mu);
    int rc = go ? play_go_locked(s, st) : 0;
    pthread_mutex_unlock(&st->life);
    return rc;
}

int vsnd_wait_drained(struct vsnd *s, struct stream *st, int ms) {
    struct timespec dl;
    clock_gettime(CLOCK_MONOTONIC, &dl);
    dl.tv_sec += ms / 1000;
    dl.tv_nsec += (long)(ms % 1000) * 1000000L;
    if (dl.tv_nsec >= 1000000000) { dl.tv_sec++; dl.tv_nsec -= 1000000000; }
    int rc = 0;
    pthread_mutex_lock(&s->mu);
    while (queued(st) && st->running && !st->failed)
        if (pthread_cond_timedwait(&s->cv, &s->mu, &dl) == ETIMEDOUT) { rc = -1; break; }
    pthread_mutex_unlock(&s->mu);
    return rc;
}

int vsnd_capture_attach(struct vsnd *s, struct stream *st) {
    if (vsnd_start(s, st)) return -1;   /* first open starts the stream; later opens find it running */
    pthread_mutex_lock(&s->mu);
    if (st->reader) { pthread_mutex_unlock(&s->mu); return 0; }   /* already attached */
    /* Periods filled before this open are stale: give them back, oldest first. */
    while (st->rcount) { cap_requeue(s, st, ready_pop(st)); st->discarded++; }
    st->reader = 1;
    pthread_mutex_unlock(&s->mu);
    return 0;
}

int vsnd_capture_recover(struct vsnd *s, struct stream *st) {
    pthread_mutex_lock(&st->life);
    release_and_wait(s, st);
    pthread_mutex_unlock(&st->life);
    pthread_mutex_lock(&s->mu);
    st->rhead = st->rcount = 0;
    for (int k = 0; k < VSND_PERIODS; k++) if (!st->per[k].busy) { st->per[k].filled = 0; st->per[k].rpos = 0; }
    st->keep_backlog = 1;
    pthread_mutex_unlock(&s->mu);
    int rc = vsnd_start(s, st);
    pthread_mutex_lock(&s->mu);
    st->keep_backlog = 0;   /* a failed start never reached the line that clears it */
    st->recoveries++;
    st->recovered_ns = now_ns();
    pthread_mutex_unlock(&s->mu);
    LOG("stream %d: capture silent for %d ms, stop/start recovery %s\n", st->id, VSND_CAP_RECOVER_MS, rc ? "failed" : "done");
    return rc;
}

/* Returns 1 if the stream has failed, in which case the caller stops it instead (decided under mu). */
int vsnd_capture_detach(struct vsnd *s, struct stream *st) {
    pthread_mutex_lock(&s->mu);
    st->reader = 0;
    int failed = st->failed;
    if (!failed)
        while (st->running && st->rcount) { cap_requeue(s, st, ready_pop(st)); st->discarded++; }   /* unread periods back */
    pthread_mutex_unlock(&s->mu);
    return failed;
}

long vsnd_read(struct vsnd *s, struct stream *st, uint8_t *buf, size_t n) {
    size_t done = 0;
    int intr = 0, recover = 0;
    pthread_mutex_lock(&s->mu);
    while (done < n) {
        while (!st->rcount) {
            if (!st->running || st->failed) goto out;
            if (st->unblock) { intr = 1; goto out; }
            struct timespec dl;
            clock_gettime(CLOCK_MONOTONIC, &dl);
            dl.tv_nsec += 100000000; if (dl.tv_nsec >= 1000000000) { dl.tv_sec++; dl.tv_nsec -= 1000000000; }
            pthread_cond_timedwait(&s->cv, &s->mu, &dl);
            if (st->rcount) break;
            uint64_t quiet = now_ns() - st->last_progress_ns;
            if (st->running && quiet > VSND_CAP_RECOVER_MS * 1000000ULL &&
                (st->recovered_ns == 0 || now_ns() - st->recovered_ns > VSND_RECOVER_WINDOW_MS * 1000000ULL)) {
                /* QEMU 8.2 can leave a capture stream silent after some start sequences (seen after a driver
                 * restart). One stop/start cycle revives it. The caller runs it outside our locks. */
                recover = 1;
                goto out;
            }
            if (st->running && quiet > VSND_STALL_MS * 1000000ULL) {
                /* The device has delivered nothing for VSND_STALL_MS: fail rather than block the reader forever. */
                st->stalls++;
                st->failed = 1;
                pthread_cond_broadcast(&s->cv);
                LOG("stream %d: no RX completion for %d ms, stream failed (stall)\n", st->id, VSND_STALL_MS);
                goto out;
            }
        }
        int k = st->ready[st->rhead];
        struct period *p = &st->per[k];
        if (p->bytes == 0) {                /* a failed or unwritten period: skip it, in order */
            ready_pop(st);
            if (st->failed) goto out;
            cap_requeue(s, st, k);
            if (st->failed) goto out;
            continue;
        }
        uint32_t avail = p->bytes - p->rpos;
        uint32_t take = (uint32_t)((n - done) < avail ? (n - done) : avail);
        memcpy(buf + done, (uint8_t *)p->mem.va + sizeof(struct snd_xfer) + p->rpos, take);
        p->rpos += take;
        done += take;
        if (p->rpos == p->bytes) {          /* hand the period back to the device */
            ready_pop(st);
            cap_requeue(s, st, k);
            if (st->failed) goto out;
        }
    }
out:
    {
        int failed = st->failed;
        pthread_mutex_unlock(&s->mu);
        if (done) return (long)done;
        if (intr) return VSND_EINTR;
        if (recover) return VSND_RECOVER;
        return failed ? -1 : 0;
    }
}

/* Drain completions. Caller holds s->mu. */
static int drain(struct vsnd *s) {
    struct period *p;
    uint32_t len;
    uint16_t before = 0;
    for (int i = 1; i < 4; i++) before += s->q[i].last_used;
    struct stream *ps = s->play >= 0 ? &s->st[s->play] : NULL, *cs = s->cap >= 0 ? &s->st[s->cap] : NULL;
    while (ps && (p = vq_pop(&s->q[VQ_TX], &len))) {
        p->busy = 0;
        if (!ps->running) { ps->returned++; continue; }   /* handed back by STOP or RELEASE: not played */
        {
            uint64_t t = now_ns();
            if (!ps->got_first) {
                ps->got_first = 1;
                ps->first_ms_last = (uint32_t)((t - ps->start_ns) / 1000000ULL);
                if (ps->first_ms_last > ps->first_ms_max) ps->first_ms_max = ps->first_ms_last;
                if (ps->first_ms_last > 200) LOG("stream %d: first completion %u ms after START\n", ps->id, ps->first_ms_last);
            } else {
                uint32_t gap = (uint32_t)((t - ps->last_progress_ns) / 1000000ULL);
                if (gap > ps->gap_ms_max) ps->gap_ms_max = gap;
                if (gap > VSND_HICCUP_MS) ps->hiccups++;
            }
            ps->last_progress_ns = t;
        }
        const struct snd_status *stt = (void *)((uint8_t *)p->mem.va + sizeof(struct snd_xfer) + ps->period_bytes);
        if (len < sizeof(struct snd_status) || stt->status != S_OK) ps->tx_errors++;
        else if (stt->latency_bytes > ps->latency_max) ps->latency_max = stt->latency_bytes;
        ps->periods_done++;
        ps->bytes_done += p->bytes;
        int any = 0;
        for (int k = 0; k < VSND_PERIODS; k++) any |= ps->per[k].busy;
        if (!any && ps->running) {
            if (ps->draining) ps->eos++;            /* the writer flushed and everything played: end of stream */
            else ps->underruns++;                   /* the writer was still live but late: a real underrun */
        }
    }
    while (cs && (p = vq_pop(&s->q[VQ_RX], &len))) {
        p->busy = 0;
        const uint8_t *pcm = (const uint8_t *)p->mem.va + sizeof(struct snd_xfer);
        int len_ok = len >= sizeof(struct snd_status) && len - sizeof(struct snd_status) <= cs->period_bytes;
        int unwritten = cs->running && len_ok && len > sizeof(struct snd_status) &&
                        poison_is(pcm, len - (uint32_t)sizeof(struct snd_status));   /* never read past the buffer */
        if (unwritten) cs->unwritten++;
        if (cs->running && !unwritten) {   /* an unwritten buffer is not progress: the watchdogs must still see silence */
            uint64_t t = now_ns();
            if (!cs->got_first) {
                cs->got_first = 1;
                cs->first_ms_last = (uint32_t)((t - cs->start_ns) / 1000000ULL);
                if (cs->first_ms_last > cs->first_ms_max) cs->first_ms_max = cs->first_ms_last;
            } else {
                uint32_t gap = (uint32_t)((t - cs->last_progress_ns) / 1000000ULL);
                if (gap > cs->gap_ms_max) cs->gap_ms_max = gap;
                if (gap > VSND_HICCUP_MS) cs->hiccups++;
            }
            cs->last_progress_ns = t;
        }
        const struct snd_status *stt = (void *)((uint8_t *)p->mem.va + sizeof(struct snd_xfer) + cs->period_bytes);
        if (!cs->running) { cs->returned++; continue; }   /* handed back by STOP or RELEASE */
        int k = (int)(p - cs->per);
        if (cs->warm) {
            /* QEMU 8.2 keeps buffering host input while no driver reads it, and hands the backlog over in a
             * burst at START (measured: 4.0 s old). Completions closer than half a period are that backlog:
             * recycle them until the device paces at real time. Cap: 8 s of backlog. */
            uint64_t t = now_ns(), half = (uint64_t)cs->period_bytes * 500000000ULL / (cs->rate * cs->channels * 2);
            if (t - cs->warm_last_ns < half && cs->stale < 400 + cs->stale_base) {
                cs->warm_last_ns = t;
                cs->stale++;
                cap_requeue(s, cs, k);
                continue;
            }
            cs->warm = 0;
        }
        /* A failed period stays in its place in the ring, marked empty (bytes 0): readers skip it in order,
         * so a drop never reorders audio, and close and open flush it like any other. */
        int bad = stt->status != S_OK || len < sizeof(struct snd_status) ||
                  len - sizeof(struct snd_status) > cs->period_bytes ||
                  (g_fault_rx_err_every > 0 && ++g_rx_done % g_fault_rx_err_every == 0) ||   /* injected fault */
                  unwritten;
        if (bad) {
            cs->drops++;
            if (!unwritten && ++cs->err_run >= 2 * VSND_PERIODS) {   /* the device only returns errors: fail, wake the reader */
                cs->failed = 1;
                pthread_cond_broadcast(&s->cv);
                LOG("stream %d: %d failed periods in a row, stream failed\n", cs->id, cs->err_run);
            }
        } else {
            cs->err_run = 0;
        }
        if (!cs->reader) {   /* nobody is listening: recycle at once, so an open never sees old audio */
            if (!bad) cs->discarded++;
            if (!cs->failed) cap_requeue(s, cs, k);
            continue;
        }
        p->bytes = bad ? 0 : len - (uint32_t)sizeof(struct snd_status);
        p->filled = 1;
        p->rpos = 0;
        ready_push(cs, k);
        if (!bad) {
            cs->periods_done++;
            cs->bytes_done += p->bytes;
        }
        int free_slots = 0;
        for (int j = 0; j < VSND_PERIODS; j++) free_slots += cs->per[j].busy;
        if (!free_slots) cs->overruns++;            /* every period sits unread: the reader is late */
    }
    void *e;
    while ((e = vq_pop(&s->q[VQ_EVT], &len))) {
        struct snd_event *ev = e;
        s->events++;
        s->last_event = ev->h.code;
        if (ev->h.code == EVT_PCM_XRUN && ev->data < (uint32_t)s->nst) s->st[ev->data].xrun_events++;
        struct dma b = {e, s->evt.pa + ((uint8_t *)e - (uint8_t *)s->evt.va), sizeof *ev};
        uint32_t l = sizeof *ev;
        int wr = 1;
        vq_add(&s->q[VQ_EVT], &b, &l, &wr, 1, e);
        vq_kick(&s->q[VQ_EVT]);
    }
    pthread_cond_broadcast(&s->cv);
    uint16_t after = 0;
    for (int i = 1; i < 4; i++) after += s->q[i].last_used;
    return (uint16_t)(after - before);
}

void *vsnd_irq_thread(void *arg) {
    struct vsnd *s = arg;
    ThreadCtl(_NTO_TCTL_IO, 0);
    /* Audio completions must not queue behind inference or shell work: run above default priority. */
    struct sched_param sp = {.sched_priority = VSND_IRQ_PRIO};
    int perr = pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp);
    if (perr) LOG("irq thread priority %d not set: %s\n", VSND_IRQ_PRIO, strerror(perr));
    struct sigevent ev;
    SIGEV_INTR_INIT(&ev);
    /* Control replies during init raised the line. Drop it before attaching, so the first interrupt
     * after attach is a fresh one; read again after attaching in case a reply landed in between. */
    uint8_t isr_pre = vdev_isr_ack(&s->dev);
    int id = s->dev.irq >= 0 ? InterruptAttachEvent(s->dev.irq, &ev, _NTO_INTR_FLAGS_TRK_MSK) : -1;
    if (id < 0) LOG("no interrupt (irq %d: %s), polling every 2 ms\n", s->dev.irq, strerror(errno));
    else LOG("irq %d attached (id %d), irq thread SCHED_FIFO %d\n", s->dev.irq, id, VSND_IRQ_PRIO);
    uint8_t isr_post = vdev_isr_ack(&s->dev);
    pthread_mutex_lock(&s->mu);
    drain(s);
    s->irq_id = id;
    s->irq_state = id >= 0 ? IRQ_ATTACHED : IRQ_POLLING;
    pthread_cond_broadcast(&s->cv);
    pthread_mutex_unlock(&s->mu);
    pthread_cond_broadcast(&s->ctl_cv);
    LOG("isr before attach %#x, after attach %#x (both cleared)\n", isr_pre, isr_post);
    /* Safe for both trigger modes.
     * Level-triggered (PCI INTx by spec): ISR must be read, dropping the line, BEFORE the interrupt is
     *   unmasked, or the still-asserted line fires again at once, an interrupt storm at FIFO 21.
     * Edge-triggered (how this QEMU x86 guest behaves): an assertion while masked is lost, and the line
     *   stays high until ISR is read, so no new edge ever comes.
     * So each wakeup: read ISR and drain until clear; unmask (only after a real interrupt); then read ISR
     * and drain until clear once more. Anything raised after that last read is a fresh edge, or a level
     * the controller sees unmasked, and wakes us again.
     * Backstop: while a stream is live, wake every 50 ms and check the rings anyway; a wakeup without an
     * interrupt that finds work counts as a rescue (a lost interrupt). */
    for (;;) {
        int timed_out = 0, got_irq = 0;
        if (id >= 0) {
            int live_stream = 0;
            for (int i = 0; i < s->nst; i++)
                live_stream |= __atomic_load_n(&s->st[i].running, __ATOMIC_RELAXED) | __atomic_load_n(&s->st[i].armed, __ATOMIC_RELAXED);
            if (live_stream) {
                uint64_t ns = 50000000ULL;
                TimerTimeout(CLOCK_MONOTONIC, _NTO_TIMEOUT_INTR, NULL, &ns, NULL);
            }
            int rc = InterruptWait(0, NULL);
            if (rc == 0) got_irq = 1;
            else if (errno == ETIMEDOUT) timed_out = 1;
        } else {
            struct timespec t = {0, 2000000};
            nanosleep(&t, NULL);
        }
        pthread_mutex_lock(&s->mu);
        s->wakeups++;
        int work = 0, first = 1;
        for (int phase = 0; phase < 2; phase++) {
            for (int pass = 0; pass < 64; pass++) {
                uint8_t isr = vdev_isr_ack(&s->dev);
                s->irqs += (isr != 0 && first && got_irq);
                first = 0;
                s->isr_queue += (isr & 1);
                s->isr_config += (isr >> 1) & 1;
                int n = drain(s);
                work += n;
                if (!isr && !n) break;
            }
            if (phase == 0) {
                if (!got_irq) break;                  /* masked only when an interrupt was delivered */
                pthread_mutex_unlock(&s->mu);
                InterruptUnmask(s->dev.irq, id);      /* the line is low now: safe for level and edge */
                pthread_mutex_lock(&s->mu);
            }
        }
        if (timed_out && work) s->rescues++;
        pthread_mutex_unlock(&s->mu);
        pthread_cond_broadcast(&s->ctl_cv);   /* a control waiter checks its queue now, not in 1 ms */
    }
    return NULL;
}

/* After the irq thread attaches: one control round trip, which must raise exactly the interrupt path. */
int vsnd_irq_selftest(struct vsnd *s) {
    struct timespec dl;
    clock_gettime(CLOCK_MONOTONIC, &dl);
    dl.tv_sec += 2;
    pthread_mutex_lock(&s->mu);
    while (s->irq_state == IRQ_PENDING)
        if (pthread_cond_timedwait(&s->cv, &s->mu, &dl) == ETIMEDOUT) break;
    int state = s->irq_state;
    uint64_t before = s->irqs;
    pthread_mutex_unlock(&s->mu);
    if (state != IRQ_ATTACHED) { LOG("selftest: irq thread %s, polling mode\n", state == IRQ_PENDING ? "never reported" : "could not attach"); return -1; }
    struct snd_query q = {{R_PCM_INFO}, 0, 1, sizeof(struct snd_pcm_info)};
    uint8_t resp[sizeof(struct snd_hdr) + sizeof(struct snd_pcm_info)];
    if (ctl(s, &q, sizeof q, resp, sizeof resp)) { LOG("selftest: control round trip failed\n"); return -1; }
    clock_gettime(CLOCK_MONOTONIC, &dl);
    dl.tv_nsec += 100000000; if (dl.tv_nsec >= 1000000000) { dl.tv_sec++; dl.tv_nsec -= 1000000000; }
    pthread_mutex_lock(&s->mu);
    while (s->irqs == before)
        if (pthread_cond_timedwait(&s->cv, &s->mu, &dl) == ETIMEDOUT) break;
    uint64_t after = s->irqs;
    pthread_mutex_unlock(&s->mu);
    LOG("selftest: control round trip done, irqs %llu -> %llu\n", (unsigned long long)before, (unsigned long long)after);
    return after > before ? 0 : -1;
}

/* Appends with snprintf, clamped: the result never exceeds cap - 1, whatever the stream count. */
static size_t put(char *o, size_t cap, size_t n, const char *fmt, ...) __attribute__((format(printf, 4, 5)));
static size_t put(char *o, size_t cap, size_t n, const char *fmt, ...) {
    if (cap == 0 || n >= cap - 1) return n;
    va_list ap;
    va_start(ap, fmt);
    int w = vsnprintf(o + n, cap - n, fmt, ap);
    va_end(ap);
    if (w < 0) return n;
    return n + (size_t)w >= cap ? cap - 1 : n + (size_t)w;
}

int vsnd_stats(struct vsnd *s, char *o, size_t cap) {
    pthread_mutex_lock(&s->mu);
    /* ctl_dead and the control queue belong to ctl_mu; read them atomically as a snapshot. */
    int dead = __atomic_load_n(&s->ctl_dead, __ATOMIC_ACQUIRE);
    size_t n = put(o, cap, 0, "irq %d attach_id %d irqs %llu wakeups %llu rescues %llu isr_queue %llu isr_config %llu events %llu last_event %#x ctl_dead %d\n",
                   s->dev.irq, s->irq_id, (unsigned long long)s->irqs, (unsigned long long)s->wakeups, (unsigned long long)s->rescues,
                   (unsigned long long)s->isr_queue, (unsigned long long)s->isr_config,
                   (unsigned long long)s->events, s->last_event, dead);
    for (int i = 0; i < 4; i++)
        n = put(o, cap, n, "vq %d used_idx %u last_used %u avail_idx %u free %u\n", i,
                __atomic_load_n(&s->q[i].used->idx, __ATOMIC_ACQUIRE), __atomic_load_n(&s->q[i].last_used, __ATOMIC_RELAXED),
                __atomic_load_n(&s->q[i].avail->idx, __ATOMIC_RELAXED), __atomic_load_n(&s->q[i].num_free, __ATOMIC_RELAXED));
    for (int i = 0; i < s->nst; i++) {
        struct stream *st = &s->st[i];
        n = put(o, cap, n, "stream %d %s rate %u ch %u periods %llu bytes %llu underruns %llu overruns %llu drops %llu xrun_events %llu returned %llu running %d eos %llu pad_bytes %llu tx_errors %llu starts %llu unblocks %llu recoveries %llu unwritten %llu stale %llu discarded %llu reader %d stalls %llu first_ms_last %u first_ms_max %u hiccups %llu gap_ms_max %u latency_max %u\n",
                i, st->dir == DIR_OUTPUT ? "play" : "capture", st->rate, st->channels,
                (unsigned long long)st->periods_done, (unsigned long long)st->bytes_done,
                (unsigned long long)st->underruns, (unsigned long long)st->overruns,
                (unsigned long long)st->drops, (unsigned long long)st->xrun_events, (unsigned long long)st->returned, st->running,
                (unsigned long long)st->eos, (unsigned long long)st->pad_bytes, (unsigned long long)st->tx_errors,
                (unsigned long long)st->starts, (unsigned long long)st->unblocks, (unsigned long long)st->recoveries, (unsigned long long)st->unwritten, (unsigned long long)st->stale, (unsigned long long)st->discarded, st->reader, (unsigned long long)st->stalls, st->first_ms_last, st->first_ms_max, (unsigned long long)st->hiccups, st->gap_ms_max, st->latency_max);
    }
    pthread_mutex_unlock(&s->mu);
    return (int)n;
}
