/* VirtIO modern PCI transport for QNX 8.0: libpci discovery, capability walk, BAR mapping,
 * physically contiguous DMA, split virtqueues. SPDX-License-Identifier: Apache-2.0 */
#include "virtio.h"

#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <sys/mman.h>
#include <sys/neutrino.h>
#include <hw/inout.h>
#include <pci/pci.h>
#include <atomic.h>

#define LOG(...) fprintf(stderr, "vsnd: " __VA_ARGS__)

static pci_devhdl_t g_hdl;
static pci_ba_t g_ba[7];
static int g_nba;
static volatile uint8_t *g_bar_va[7];

/* DMA memory lives in named, physically contiguous shared-memory objects (/io-vsnd.dma.NNN). A process's own
 * anonymous memory is freed the moment it dies, but the device does not die with it: a driver killed while
 * capture runs leaves QEMU writing audio into pages the kernel has already handed to someone else (seen
 * 2026-12-08: the guest kernel faulted in procmgr_termer, tearing down another process). Named objects outlive
 * the process, so a dead driver's device writes only into memory that is still ours. The next io-vsnd resets
 * the device first and only then unlinks the old objects (dma_reclaim). */
#define DMA_MAX 64
static int g_dma_seq;
static int g_dma_anon;   /* test only (io-vsnd -A): the old anonymous DMA memory, freed when the process dies */
void dma_set_anon(int on) { g_dma_anon = on; }

static void dma_name(char *buf, size_t cap, int i) { snprintf(buf, cap, "/io-vsnd.dma.%03d", i); }

void dma_reclaim(void) {   /* call only after a device reset: nothing can DMA into these any more */
    char name[32];
    int n = 0;
    for (int i = 0; i < DMA_MAX; i++) {
        dma_name(name, sizeof name, i);
        if (shm_unlink(name) == 0) n++;
    }
    if (n) LOG("reclaimed %d DMA objects left by a previous io-vsnd (device reset first)\n", n);
}

int dma_alloc(struct dma *d, size_t len) {
    len = (len + 4095) & ~(size_t)4095;
    if (g_dma_anon) {
        void *q = mmap(NULL, len, PROT_READ | PROT_WRITE | PROT_NOCACHE, MAP_SHARED | MAP_PHYS | MAP_ANON, NOFD, 0);
        if (q == MAP_FAILED) return -1;
        off64_t qa; size_t qc;
        if (mem_offset64(q, NOFD, len, &qa, &qc) != 0 || qc < len) { munmap(q, len); return -1; }
        memset(q, 0, len); d->va = q; d->pa = (uint64_t)qa; d->len = len; return 0;
    }
    if (g_dma_seq >= DMA_MAX) return -1;
    char name[32];
    dma_name(name, sizeof name, g_dma_seq++);
    int fd = shm_open(name, O_RDWR | O_CREAT | O_EXCL, 0600);
    if (fd < 0) { LOG("shm_open %s: %s\n", name, strerror(errno)); return -1; }
    if (shm_ctl(fd, SHMCTL_ANON | SHMCTL_PHYS, 0, len) == -1) {   /* physically contiguous, zeroed */
        LOG("shm_ctl %s: %s\n", name, strerror(errno));
        close(fd);
        shm_unlink(name);
        return -1;
    }
    void *p = mmap(NULL, len, PROT_READ | PROT_WRITE | PROT_NOCACHE, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) { shm_unlink(name); return -1; }
    off64_t pa;
    size_t contig;
    if (mem_offset64(p, NOFD, len, &pa, &contig) != 0 || contig < len) {
        munmap(p, len);
        if (!g_dma_anon) shm_unlink(name);
        return -1;
    }
    memset(p, 0, len);
    d->va = p;
    d->pa = (uint64_t)pa;
    d->len = len;
    return 0;
}

void dma_free(struct dma *d) {
    if (d->va) munmap(d->va, d->len);
    d->va = NULL;
}

static volatile uint8_t *bar_map(int bar) {
    for (int i = 0; i < g_nba; i++) {
        if (g_ba[i].bar_num != bar) continue;
        if (g_ba[i].type != pci_asType_e_MEM) { LOG("BAR%d is not memory space\n", bar); return NULL; }
        if (!g_bar_va[bar]) {
            void *p = mmap_device_memory(NULL, g_ba[i].size, PROT_READ | PROT_WRITE | PROT_NOCACHE, 0, g_ba[i].addr);
            if (p == MAP_FAILED) return NULL;
            g_bar_va[bar] = p;
        }
        return g_bar_va[bar];
    }
    return NULL;
}

static void probe_fail(void) {
    for (int i = 0; i < 7; i++) {
        if (!g_bar_va[i]) continue;
        for (int k = 0; k < g_nba; k++)
            if (g_ba[k].bar_num == i) munmap_device_memory((void *)g_bar_va[i], g_ba[k].size);
        g_bar_va[i] = NULL;
    }
    if (g_hdl) pci_device_detach(g_hdl);
    g_hdl = NULL;
}

/* Single-instance by design: one io-vsnd process drives one virtio-sound function (-i picks which). */
int vdev_probe(struct vdev *v, int instance) {
    memset(v, 0, sizeof *v);
    pci_bdf_t bdf = pci_device_find(instance, VIRTIO_PCI_VENDOR, VIRTIO_PCI_DEV_SOUND, PCI_CCODE_ANY);
    if (bdf == PCI_BDF_NONE) {
        LOG("no virtio-sound PCI function (1af4:1059) found\n");
        return -1;
    }
    pci_err_t err;
    g_hdl = pci_device_attach(bdf, pci_attachFlags_EXCLUSIVE_OWNER, &err);
    if (!g_hdl) {
        LOG("pci_device_attach failed: %s\n", pci_strerror(err));
        return -1;
    }
    g_nba = (int)(sizeof g_ba / sizeof g_ba[0]);
    if ((err = pci_device_read_ba(g_hdl, &g_nba, g_ba, pci_reqType_e_UNSPECIFIED)) != PCI_ERR_OK) {
        LOG("pci_device_read_ba failed: %s\n", pci_strerror(err));
        probe_fail(); return -1;
    }
    /* Memory decode and bus mastering on; INTx Disable (bit 10) off, since we use the legacy line. */
    pci_cmd_t cmd = 0, cmd_now = 0;
    if ((err = pci_device_read_cmd(bdf, &cmd)) != PCI_ERR_OK) { LOG("read cmd: %s\n", pci_strerror(err)); probe_fail(); return -1; }
    pci_cmd_t want = (pci_cmd_t)((cmd | (1u << 1) | (1u << 2)) & ~(1u << 10));
    if ((err = pci_device_write_cmd(g_hdl, want, &cmd_now)) != PCI_ERR_OK) { LOG("write cmd: %s\n", pci_strerror(err)); probe_fail(); return -1; }
    pci_device_read_cmd(bdf, &cmd_now);
    pci_stat_t stat = 0;
    if ((err = pci_device_read_status(bdf, &stat)) != PCI_ERR_OK) { LOG("read status: %s\n", pci_strerror(err)); probe_fail(); return -1; }
    LOG("pci command %#x -> %#x, status %#x\n", (unsigned)cmd, (unsigned)cmd_now, (unsigned)stat);
    if (!(stat & (1u << 4))) { LOG("no capability list (status bit 4 clear)\n"); probe_fail(); return -1; }

    /* Walk the capability list for VirtIO vendor caps (id 0x09). The first cap of each type wins (spec 4.1.4). */
    uint8_t ptr = 0;
    if (pci_device_cfg_rd8(bdf, 0x34, &ptr) != PCI_ERR_OK) { probe_fail(); return -1; }
    ptr &= (uint8_t)~3u;
    int found = 0;
    uint32_t notify_len = 0;
    for (int guard = 0; ptr >= 0x40 && guard < 48; guard++) {
        uint8_t id = 0, next = 0, type = 0, bar = 0;
        uint32_t off = 0, len = 0;
        if (pci_device_cfg_rd8(bdf, ptr, &id) != PCI_ERR_OK || pci_device_cfg_rd8(bdf, ptr + 1, &next) != PCI_ERR_OK) {
            LOG("cfg read failed at cap %#x\n", ptr); probe_fail(); return -1;
        }
        next &= (uint8_t)~3u;
        if (id == 0x09) {
            uint8_t cap_len = 0;
            if (pci_device_cfg_rd8(bdf, ptr + 2, &cap_len) != PCI_ERR_OK ||
                pci_device_cfg_rd8(bdf, ptr + 3, &type) != PCI_ERR_OK || pci_device_cfg_rd8(bdf, ptr + 4, &bar) != PCI_ERR_OK ||
                pci_device_cfg_rd32(bdf, ptr + 8, &off) != PCI_ERR_OK || pci_device_cfg_rd32(bdf, ptr + 12, &len) != PCI_ERR_OK) {
                LOG("cfg read failed in virtio cap %#x\n", ptr); probe_fail(); return -1;
            }
            /* Only types 1-4 point into a BAR we use. PCI_CFG (5) carries a meaningless BAR field
             * and shared-memory caps (8) are not ours: skip them before mapping anything. */
            int bit = (type >= VIRTIO_PCI_CAP_COMMON_CFG && type <= VIRTIO_PCI_CAP_DEVICE_CFG) ? 1 << (type - 1) : 0;
            if (!bit || (found & bit)) { ptr = next; continue; }
            if (cap_len < 16 || (type == VIRTIO_PCI_CAP_NOTIFY_CFG && cap_len < 20)) {
                LOG("cap type %u has cap_len %u\n", type, cap_len); probe_fail(); return -1;
            }
            if (bar > 5) { LOG("cap type %u names invalid BAR%u\n", type, bar); probe_fail(); return -1; }
            uint64_t bsz = 0;
            for (int i = 0; i < g_nba; i++) if (g_ba[i].bar_num == bar) bsz = g_ba[i].size;
            if ((uint64_t)off + len > bsz) {
                LOG("cap type %u region %u+%u exceeds BAR%u size %llu\n", type, off, len, bar, (unsigned long long)bsz);
                probe_fail(); return -1;
            }
            volatile uint8_t *base = bar_map(bar);
            if (!base) { LOG("cannot map BAR%u (cap type %u)\n", bar, type); probe_fail(); return -1; }
            LOG("cap type %u -> BAR%u +0x%x len 0x%x\n", type, bar, off, len);
            switch (type) {
            case VIRTIO_PCI_CAP_COMMON_CFG:
                if (len < sizeof(struct virtio_pci_common_cfg)) { LOG("common cfg too short\n"); probe_fail(); return -1; }
                v->common = (void *)(base + off); break;
            case VIRTIO_PCI_CAP_NOTIFY_CFG:
                v->notify_base = base + off;
                notify_len = len;
                if (pci_device_cfg_rd32(bdf, ptr + 16, &v->notify_mul) != PCI_ERR_OK) { probe_fail(); return -1; }
                break;
            case VIRTIO_PCI_CAP_ISR_CFG:
                if (len < 1) { LOG("ISR cap has zero length\n"); probe_fail(); return -1; }
                v->isr = base + off; break;
            case VIRTIO_PCI_CAP_DEVICE_CFG: v->devcfg = base + off; v->devcfg_len = len; break;
            }
            found |= bit;
        }
        ptr = next;
    }
    if (found != 15) {
        LOG("missing virtio capabilities (mask %x)\n", found);
        probe_fail(); return -1;
    }
    v->notify_len = notify_len;
    pci_irq_t irq[2];
    int nirq = 2;
    if (pci_device_read_irq(g_hdl, &nirq, irq) == PCI_ERR_OK && nirq > 0) v->irq = irq[0];
    else v->irq = -1;
    LOG("virtio-sound at %x:%x.%x, irq %d (of %d), notify_mul %u\n",
        PCI_BUS(bdf), PCI_DEV(bdf), PCI_FUNC(bdf), v->irq, nirq, v->notify_mul);
    return 0;
}

/* Reset and wait for the device to acknowledge, at most 100 ms. */
int vdev_reset(struct vdev *v) {
    v->common->device_status = 0;
    for (int i = 0; i < 1000; i++) {
        if (v->common->device_status == 0) return 0;
        struct timespec t = {0, 100000};
        nanosleep(&t, NULL);
    }
    LOG("reset not acknowledged (status %#x)\n", v->common->device_status);
    return -1;
}

int vdev_negotiate(struct vdev *v, uint64_t want, uint64_t *got) {
    if (vdev_reset(v)) return -1;
    v->common->device_status = VIRTIO_STATUS_ACK;
    v->common->device_status |= VIRTIO_STATUS_DRIVER;
    uint64_t dev = 0;
    for (uint32_t sel = 0; sel < 2; sel++) {
        v->common->device_feature_select = sel;
        dev |= (uint64_t)v->common->device_feature << (32 * sel);
    }
    uint64_t f = dev & (want | (1ULL << VIRTIO_F_VERSION_1));
    if (!(f & (1ULL << VIRTIO_F_VERSION_1))) { LOG("device lacks VERSION_1\n"); return -1; }
    for (uint32_t sel = 0; sel < 2; sel++) {
        v->common->driver_feature_select = sel;
        v->common->driver_feature = (uint32_t)(f >> (32 * sel));
    }
    v->common->device_status |= VIRTIO_STATUS_FEATURES_OK;
    if (!(v->common->device_status & VIRTIO_STATUS_FEATURES_OK)) { LOG("FEATURES_OK refused\n"); return -1; }
    LOG("features: device offers %#llx, driver accepts %#llx, FEATURES_OK set\n",
        (unsigned long long)dev, (unsigned long long)f);
    *got = f;
    return 0;
}

int vq_setup(struct vdev *v, struct vq *q, int index) {
    memset(q, 0, sizeof *q);
    v->common->queue_select = (uint16_t)index;
    uint16_t n = v->common->queue_size, dev_max = n;
    if (n == 0) return -1;
    if (n > 256) n = 256;
    v->common->queue_size = n;
    size_t desc_sz = 16u * n, avail_sz = 6u + 2u * n, used_off = (desc_sz + avail_sz + 4095) & ~4095u;
    size_t used_sz = 6u + 8u * n;
    if (dma_alloc(&q->ring, used_off + used_sz)) return -1;
    q->index = index;
    q->size = n;
    q->desc = q->ring.va;
    q->avail = (void *)((uint8_t *)q->ring.va + desc_sz);
    q->used = (void *)((uint8_t *)q->ring.va + used_off);
    for (uint16_t i = 0; i < n; i++) q->desc[i].next = (uint16_t)(i + 1);
    q->free_head = 0;
    q->num_free = n;
    uint64_t d = q->ring.pa, a = q->ring.pa + desc_sz, u = q->ring.pa + used_off;
    v->common->queue_desc_lo = (uint32_t)d;   v->common->queue_desc_hi = (uint32_t)(d >> 32);
    v->common->queue_driver_lo = (uint32_t)a; v->common->queue_driver_hi = (uint32_t)(a >> 32);
    v->common->queue_device_lo = (uint32_t)u; v->common->queue_device_hi = (uint32_t)(u >> 32);
    size_t noff = (size_t)v->common->queue_notify_off * v->notify_mul;
    if (noff + 2 > v->notify_len) {
        LOG("queue %d: notify offset %zu outside notify cap (len %u)\n", index, noff, v->notify_len);
        dma_free(&q->ring); return -1;
    }
    q->notify = (volatile uint16_t *)(v->notify_base + noff);
    v->common->queue_enable = 1;
    if (v->common->queue_enable != 1) { LOG("queue %d: enable did not stick\n", index); return -1; }
    LOG("queue %d: size %u (device max %u), ring pa %#llx, notify_off %u, enabled\n", index, n, dev_max,
        (unsigned long long)d, v->common->queue_notify_off);
    return 0;
}

int vdev_driver_ok(struct vdev *v) {
    v->common->device_status |= VIRTIO_STATUS_DRIVER_OK;
    uint8_t st = v->common->device_status;
    int bad = (st & (VIRTIO_STATUS_FAILED | VIRTIO_STATUS_NEEDS_RESET)) || !(st & VIRTIO_STATUS_DRIVER_OK);
    LOG("device_status %#x after DRIVER_OK%s\n", st, bad ? " (rejected)" : "");
    return bad ? -1 : 0;
}

int vq_add(struct vq *q, const struct dma *bufs, const uint32_t *lens, const int *write, int n, void *cookie) {
    if (q->num_free < n) return -1;
    uint16_t head = q->free_head, i = head, last = head;
    for (int k = 0; k < n; k++) {
        q->desc[i].addr = bufs[k].pa;
        q->desc[i].len = lens[k];
        q->desc[i].flags = (uint16_t)((write[k] ? VRING_DESC_F_WRITE : 0) | (k + 1 < n ? VRING_DESC_F_NEXT : 0));
        last = i;
        i = q->desc[i].next;
    }
    q->free_head = q->desc[last].next;
    q->num_free = (uint16_t)(q->num_free - n);
    q->cookie[head] = cookie;
    q->avail->ring[q->avail->idx % q->size] = head;
    __sync_synchronize();
    q->avail->idx++;
    return head;
}

void vq_kick(struct vq *q) {
    __sync_synchronize();
    *q->notify = (uint16_t)q->index;
}

void *vq_pop(struct vq *q, uint32_t *len) {
    uint16_t used_idx = *(volatile uint16_t *)&q->used->idx;
    if (q->last_used == used_idx) return NULL;
    __sync_synchronize();   /* read the used element only after seeing idx advance */
    struct vring_used_elem e = q->used->ring[q->last_used % q->size];
    q->last_used++;
    if (e.id >= q->size) { LOG("queue %d: device returned head %u >= size %u\n", q->index, e.id, q->size); return NULL; }
    uint16_t head = (uint16_t)e.id, i = head, n = 1;
    while (q->desc[i].flags & VRING_DESC_F_NEXT) { i = q->desc[i].next; n++; }
    q->desc[i].next = q->free_head;
    q->free_head = head;
    q->num_free = (uint16_t)(q->num_free + n);
    if (len) *len = e.len;
    return q->cookie[head];
}

uint8_t vdev_isr_ack(struct vdev *v) { return *v->isr; } /* reading ISR clears it */
