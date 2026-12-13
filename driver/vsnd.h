/* virtio-snd protocol (VirtIO 1.2, section 5.14) and the driver's stream state. SPDX-License-Identifier: Apache-2.0 */
#ifndef VSND_H
#define VSND_H
#include <pthread.h>
#include <stdint.h>
#include "virtio.h"

enum { VQ_CTL = 0, VQ_EVT = 1, VQ_TX = 2, VQ_RX = 3 };

enum {
    R_JACK_INFO = 1, R_PCM_INFO = 0x100, R_PCM_SET_PARAMS, R_PCM_PREPARE, R_PCM_RELEASE, R_PCM_START, R_PCM_STOP,
    R_CHMAP_INFO = 0x200,
    EVT_JACK_CONNECTED = 0x1000, EVT_JACK_DISCONNECTED, EVT_PCM_PERIOD_ELAPSED = 0x1100, EVT_PCM_XRUN,
    S_OK = 0x8000, S_BAD_MSG, S_NOT_SUPP, S_IO_ERR
};
enum { DIR_OUTPUT = 0, DIR_INPUT = 1 };
enum { FMT_S16 = 5 };
static const uint32_t vsnd_rates[] = {5512, 8000, 11025, 16000, 22050, 32000, 44100, 48000, 64000, 88200, 96000, 176400, 192000, 384000};

struct snd_cfg { uint32_t jacks, streams, chmaps; };
struct snd_hdr { uint32_t code; };
struct snd_query { struct snd_hdr h; uint32_t start_id, count, size; };
struct snd_pcm_info { uint32_t hda_fn_nid, features; uint64_t formats, rates; uint8_t direction, ch_min, ch_max, pad[5]; };
struct snd_pcm_hdr { struct snd_hdr h; uint32_t stream_id; };
struct snd_set_params { struct snd_pcm_hdr p; uint32_t buffer_bytes, period_bytes, features; uint8_t channels, format, rate, pad; };
struct snd_xfer { uint32_t stream_id; };
struct snd_status { uint32_t status, latency_bytes; };
struct snd_event { struct snd_hdr h; uint32_t data; };

#define VSND_PERIODS 8
#define VSND_PREFILL 2         /* playback: periods queued before START */
#define VSND_STALL_MS 5000    /* no completion for 5 s with a full queue: a dead device. QEMU 8.2 pa pauses up to 2.9 s on resume after idle */
#define VSND_HICCUP_MS 100     /* a gap between completions longer than this (5 periods) is counted as a hiccup */
#define VSND_EINTR (-2)        /* vsnd_write: unblocked by a signal before accepting any bytes */
#define VSND_RECOVER (-3)      /* vsnd_read: capture went silent; the caller runs vsnd_capture_recover */
#define VSND_CAP_RECOVER_MS 1000   /* capture: no completion for this long with a reader waiting: try one recovery */
#define VSND_RECOVER_WINDOW_MS 10000   /* a second silence within this window after a recovery is a dead device */
#define VSND_MAX_STREAMS 8
#define VSND_IRQ_PRIO 21
enum { IRQ_PENDING, IRQ_ATTACHED, IRQ_POLLING };

/* One in-flight period: header, PCM, status, all in one DMA block. */
struct period {
    struct dma mem;            /* [xfer | pcm ... | status] */
    uint32_t bytes;            /* PCM bytes valid */
    int busy;                  /* queued on the device */
    int filled;                /* capture: holds data not yet read */
    uint32_t rpos;             /* capture: read offset */
};

struct stream {
    int id, dir, running, opened;
    int armed;                 /* playback: PREPAREd, periods may queue, START not yet sent */
    int draining;              /* playback: the writer flushed; an empty queue now is end of stream */
    int failed;                /* START was refused; the stream is released, writes fail with EIO */
    int unblock;               /* a blocked client got a signal; the writer returns early */
    int active_rcvid;          /* rcvid of the client request this stream is serving, 0 if none (under mu) */
    int reader;                /* capture: a client holds pcm0c open; without one, periods are recycled */
    int warm;                  /* capture: just started; completions arriving in a burst are host backlog */
    int keep_backlog;          /* capture: the next start is a stall recovery; its burst is live audio, keep it */
    uint64_t warm_last_ns, stale_base;   /* capture warm-up: time of the last completion; stale count at START */
    pthread_mutex_t life;      /* lifecycle lock: PREPARE/START/STOP/RELEASE; taken before mu, never under it */
    pthread_mutex_t io;        /* one read or write request at a time per stream (threads may share an fd) */
    uint32_t fill;             /* playback: bytes already copied into per[next], not yet queued */
    int err_run;               /* consecutive failed capture periods; stops the requeue loop at a limit */
    struct snd_pcm_info info;
    uint32_t rate, channels, period_bytes;
    struct period per[VSND_PERIODS];
    int next;                  /* playback: next period to fill */
    int ready[VSND_PERIODS];   /* capture: completed period indices in the order the device completed them */
    int rhead, rcount;         /* capture: FIFO head and length (under mu) */
    /* our own software counters */
    uint64_t periods_done, bytes_done, underruns, overruns, drops, xrun_events, returned;
    uint64_t eos, pad_bytes, tx_errors, starts;   /* playback: ends of stream, silence padded at flush, bad TX status, STARTs */
    uint64_t unblocks;         /* io_unblock calls that woke this stream's writer or reader */
    uint64_t recoveries;       /* capture: stop/start cycles that revived a silent stream */
    uint64_t recovered_ns;     /* capture: when the last recovery ran */
    uint64_t unwritten;        /* capture: completions whose buffer still held our poison: the device wrote nothing */
    uint64_t stale;            /* capture: backlog periods recycled at START (QEMU buffered them while we were away) */
    uint64_t discarded;        /* capture: periods recycled with no reader, or flushed at open (stale) */
    uint64_t stalls;           /* playback: the device took nothing for VSND_STALL_MS with periods queued */
    uint64_t last_progress_ns; /* playback: monotonic time of START or the last TX completion (under mu) */
    uint64_t start_ns;         /* playback: when START was sent */
    int got_first;             /* playback: first completion since START seen */
    uint32_t first_ms_last, first_ms_max;   /* playback: START to first TX completion, last stream and worst */
    uint64_t hiccups;          /* playback: gaps between completions over VSND_HICCUP_MS that the stream survived */
    uint32_t gap_ms_max;       /* playback: longest gap between TX completions inside a running stream */
    uint32_t latency_max;      /* playback: largest latency_bytes the device reported in a TX status */
};

struct vsnd {
    struct vdev dev;
    struct vq q[4];
    struct snd_cfg cfg;
    struct stream st[VSND_MAX_STREAMS];
    int nst, play, cap;        /* chosen stream indices */
    pthread_mutex_t mu;
    pthread_cond_t cv;
    struct dma ctl;            /* control request scratch */
    struct dma evt;            /* event buffers */
    uint64_t irqs, wakeups;    /* wakeups with ISR set, and all wakeups */
    uint64_t isr_queue, isr_config, events;   /* ISR bit 0, ISR bit 1, event-queue messages */
    uint64_t rescues;          /* backstop wakeups (no interrupt) that found completed buffers: a lost interrupt */
    uint32_t last_event;       /* code of the last event-queue message */
    int irq_id;                /* InterruptAttachEvent id, -1 when polling */
    int irq_state;             /* IRQ_PENDING, IRQ_ATTACHED or IRQ_POLLING; under mu, signalled on cv */
    pthread_mutex_t ctl_mu;    /* serialises control requests; never held with mu */
    pthread_cond_t ctl_cv;     /* irq thread pokes it on every wakeup; ctl() also polls every 1 ms */
    int ctl_dead;              /* a control request timed out; device must be restarted */
    uint32_t ctl_last_len;     /* bytes the device wrote in the last control reply */
};

int  vsnd_init(struct vsnd *s, int instance, uint32_t play_rate, uint32_t cap_rate, uint32_t period_ms);
int  vsnd_start(struct vsnd *s, struct stream *st);
int  vsnd_stop(struct vsnd *s, struct stream *st);
/* Unblock protocol. io_write/io_read bracket their work with vsnd_io_begin/vsnd_io_end. An unblock pulse
 * for that rcvid wakes the worker, which then sends the one and only reply (partial count or EINTR).
 * vsnd_unblock returns 1 if it owned the rcvid, 0 if no request of ours is blocked on it. */
void vsnd_io_begin(struct vsnd *s, struct stream *st, int rcvid);
void vsnd_io_end(struct vsnd *s, struct stream *st);
int  vsnd_unblock(struct vsnd *s, struct stream *st, int rcvid);
/* Capture stays running once started: QEMU 8.2 feeds zeros to a capture stream that was released and
 * started again. attach flushes periods captured before the open; detach lets the device keep going. */
int  vsnd_capture_attach(struct vsnd *s, struct stream *st);
int  vsnd_capture_recover(struct vsnd *s, struct stream *st);   /* STOP, RELEASE, PREPARE, START; keeps the reader */
int  vsnd_capture_detach(struct vsnd *s, struct stream *st);   /* 1: the stream failed; stop it */
int  vsnd_flush(struct vsnd *s, struct stream *st);   /* playback: queue the tail (padded), START if needed, mark draining */
int  vsnd_wait_drained(struct vsnd *s, struct stream *st, int ms);   /* playback: 0 once every period has completed */
long vsnd_write(struct vsnd *s, struct stream *st, const uint8_t *buf, size_t n);   /* blocks for free periods */
long vsnd_read(struct vsnd *s, struct stream *st, uint8_t *buf, size_t n);          /* blocks for data */
void *vsnd_irq_thread(void *arg);
int  vsnd_stats(struct vsnd *s, char *out, size_t cap);
int  vsnd_irq_selftest(struct vsnd *s);
void vsnd_set_fault_tx_after(long n);   /* tests only: stop TX notifications after n periods */
void vsnd_set_fault_rx_after(long n);   /* tests only: stop RX notifications after n periods */
void vsnd_set_fault_rx_err_every(long n);   /* tests only: treat every nth RX completion as failed */   /* 0 when a control completion arrives by interrupt */

#endif
