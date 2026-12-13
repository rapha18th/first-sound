/* VirtIO 1.x over PCI (modern), split virtqueues. SPDX-License-Identifier: Apache-2.0 */
#ifndef VSND_VIRTIO_H
#define VSND_VIRTIO_H
#include <stdint.h>
#include <stddef.h>

#define VIRTIO_PCI_VENDOR        0x1AF4
#define VIRTIO_ID_SOUND          25
#define VIRTIO_PCI_DEV_SOUND     (0x1040 + VIRTIO_ID_SOUND) /* 0x1059 */

/* PCI vendor capability cfg_type */
#define VIRTIO_PCI_CAP_COMMON_CFG 1
#define VIRTIO_PCI_CAP_NOTIFY_CFG 2
#define VIRTIO_PCI_CAP_ISR_CFG    3
#define VIRTIO_PCI_CAP_DEVICE_CFG 4

/* device status */
#define VIRTIO_STATUS_ACK         1
#define VIRTIO_STATUS_DRIVER      2
#define VIRTIO_STATUS_DRIVER_OK   4
#define VIRTIO_STATUS_FEATURES_OK 8
#define VIRTIO_STATUS_NEEDS_RESET 64
#define VIRTIO_STATUS_FAILED      128

#define VIRTIO_F_VERSION_1        32

struct virtio_pci_common_cfg {
    volatile uint32_t device_feature_select;
    volatile uint32_t device_feature;
    volatile uint32_t driver_feature_select;
    volatile uint32_t driver_feature;
    volatile uint16_t msix_config;
    volatile uint16_t num_queues;
    volatile uint8_t  device_status;
    volatile uint8_t  config_generation;
    volatile uint16_t queue_select;
    volatile uint16_t queue_size;
    volatile uint16_t queue_msix_vector;
    volatile uint16_t queue_enable;
    volatile uint16_t queue_notify_off;
    volatile uint32_t queue_desc_lo, queue_desc_hi;
    volatile uint32_t queue_driver_lo, queue_driver_hi;
    volatile uint32_t queue_device_lo, queue_device_hi;
};

#define VRING_DESC_F_NEXT  1
#define VRING_DESC_F_WRITE 2

struct vring_desc { uint64_t addr; uint32_t len; uint16_t flags; uint16_t next; };
struct vring_avail { uint16_t flags; uint16_t idx; uint16_t ring[]; };
struct vring_used_elem { uint32_t id; uint32_t len; };
struct vring_used { uint16_t flags; uint16_t idx; struct vring_used_elem ring[]; };

/* One DMA region: virtual pointer and the bus address the device sees. */
struct dma { void *va; uint64_t pa; size_t len; };

struct vq {
    int index;
    uint16_t size;
    struct dma ring;                 /* desc + avail + used, physically contiguous */
    struct vring_desc *desc;
    struct vring_avail *avail;
    struct vring_used *used;
    uint16_t free_head, num_free, last_used;
    volatile uint16_t *notify;       /* doorbell */
    void *cookie[256];               /* per-head user data; vq_setup caps size at 256 */
};

struct vdev {
    struct virtio_pci_common_cfg *common;
    volatile uint8_t *isr;
    volatile uint8_t *devcfg;
    volatile uint8_t *notify_base;
    uint32_t notify_mul, notify_len, devcfg_len;
    int irq;
};

int  dma_alloc(struct dma *d, size_t len);
void dma_free(struct dma *d);
void dma_reclaim(void);
void dma_set_anon(int on);   /* tests only: anonymous DMA memory, freed at process death */   /* unlink DMA objects of a dead predecessor; only after a device reset */

int  vdev_probe(struct vdev *v, int instance);          /* find + map BARs + caps */
int  vdev_negotiate(struct vdev *v, uint64_t want, uint64_t *got);
int  vq_setup(struct vdev *v, struct vq *q, int index);
int  vdev_driver_ok(struct vdev *v);       /* -1 if the device set FAILED or NEEDS_RESET */
int  vdev_reset(struct vdev *v);

/* Add a chain of n buffers (out first, then in). Returns head or -1. */
int  vq_add(struct vq *q, const struct dma *bufs, const uint32_t *lens, const int *write, int n, void *cookie);
void vq_kick(struct vq *q);
/* Pop one completed chain. Returns cookie or NULL; *len gets bytes written by device. */
void *vq_pop(struct vq *q, uint32_t *len);
uint8_t vdev_isr_ack(struct vdev *v);

#endif
