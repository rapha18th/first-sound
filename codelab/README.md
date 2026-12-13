# Codelab: write a virtio-snd driver for QNX 8.0

You will give a QNX 8.0 QEMU guest a working sound card: playback to the host speaker and capture from a host source, served as files under `/dev/vsnd`. Then you will prove it, sample by sample.

Every step points at the real code in this repository and at the bug that step is there to prevent. Each of those bugs happened during the build.

**You need:** QNX SDP 8.0 with a QNX Everywhere licence, Linux or WSL2 with KVM, and QEMU 8.2 or later (it has `virtio-sound-pci`). About two hours.

**You will learn:**
- how a virtio 1.x device looks from a QNX process: PCI capabilities, virtqueues, interrupts
- how a resource manager turns a device into files that `cat`, `dd` and your own programs can use
- why a killed driver can crash a kernel, and how to make sure yours never does
- how to test audio without trusting your ears

---

## Step 1. Boot a guest that has a sound card

```
source ~/qnx800/qnxsdp-env.sh
make TARGET=x86_64        # builds io-vsnd, vsnd-tone, nzeved and the tests into build/x86_64
bash tools/mkvm.sh        # mkqnximage --type=qemu --arch=x86_64, with those binaries in /system/bin
bash tools/vm_boot.sh     # adds: -audiodev pa,id=snd0 -device virtio-sound-pci,audiodev=snd0,streams=2
```

Log in with `ssh -p 2222 root@localhost` (the key `mkvm.sh` installed), or run one command with `bash tools/vm_ssh.sh 'command'`.

On the guest, the PCI bus has a device with vendor `1af4` and device `1059`. That is virtio-sound. Nothing in the stock QNX 8.0 QEMU image claims it.

## Step 2. Find the device and map only what you need

Open `driver/virtio_pci.c`. `pci_device_find` locates `1af4:1059` and `pci_device_attach` claims it. A virtio 1.x device describes itself through vendor-specific PCI capabilities. Each one points to a region inside a BAR: common config, notify, ISR and device config.

> **Bug 1.** The first version mapped a BAR for every capability it saw, including types it did not understand, and failed on BAR0. Map only capability types 1 to 4, and check that each region fits inside its BAR.

Use `mmap_device_memory` for each region. Read `device_feature`, accept `VIRTIO_F_VERSION_1`, set `FEATURES_OK`, and read the status back to confirm the device agreed.

## Step 3. Virtqueues live in memory the device can reach

virtio-snd has four queues: control (0), event (1), TX for playback (2) and RX for capture (3). Each queue needs a descriptor table, an available ring and a used ring in physically contiguous memory.

```c
int fd = shm_open(name, O_RDWR | O_CREAT | O_EXCL, 0600);
shm_ctl(fd, SHMCTL_ANON | SHMCTL_PHYS, 0, len);   /* physically contiguous, zeroed */
```

Look up the physical address with `mem_offset64` and hand it to the device.

> **Bug 23, the worst of the build.** The first version used anonymous memory. Killing `io-vsnd` mid-capture crashed the QNX kernel. The device does not die with your process. QEMU kept writing audio into pages the kernel had already given to someone else. Named shared-memory objects outlive the process. The next `io-vsnd` resets the device first and only then reclaims the old objects. `tools/kill_torture.sh` proves it: the old code fell over on the 4th SIGKILL, the fixed code survived 8 of 8.

## Step 4. Interrupts: never lose one

`driver/vsnd.c` attaches with `InterruptAttachEvent` and services the line in a thread at `SCHED_FIFO` priority 21. Reading the virtio ISR register acknowledges the interrupt and drops the line.

PCI INTx is level-triggered by spec, but in this QEMU x86 guest it behaves as edge-triggered: an assertion while the interrupt is masked is lost, and no new edge comes until the ISR is read. One order is safe for both. On each wakeup:

1. Read the ISR and drain every used ring until the ISR reads clear.
2. Unmask, and only after a real interrupt.
3. Read the ISR and drain once more.

Reading before the unmask keeps a level-triggered line from firing again at once. The second read catches anything an edge-triggered line raised in between. Anything after that last read wakes the thread again.

> **Bugs 3, 12 and 15.** The interrupt was lost at attach (clear the ISR before and after), lost at runtime (an assertion landed while the line was masked), and could storm (an unmask before the line was low). The driver runs a self-test at start that proves one interrupt arrives, and keeps a 50 ms backstop timer.

## Step 5. Talk to the device: PCM control

Control requests go on queue 0 as a request and a response buffer. You need `PCM_INFO`, `PCM_SET_PARAMS`, `PCM_PREPARE`, `PCM_START`, `PCM_STOP` and `PCM_RELEASE`.

> **Bug 2.** The reply struct was padded to 8 bytes by the compiler, so every stream field was read 4 bytes late. Parse replies from a byte buffer at fixed offsets and add a static size assert.

QEMU 8.2 answers `PCM_INFO` with a shorter used length than the spec's struct size. Validate the fields one by one and ignore the length.

## Step 6. Playback

Each period you queue on TX is a header (`stream_id`), the PCM bytes, and a status the device writes back.

> **Bug 7.** Writers hand you arbitrary sizes. Queue only whole periods; accumulate the rest and pad the tail at close.
>
> **Bug 8.** `START` on an empty queue underruns at once. Prefill two periods first, and keep end of stream separate from underrun.
>
> **Bug 13.** Never reuse a DMA buffer the device still holds. Refuse a restart until every period has come back.

## Step 7. A resource manager makes it a file

`driver/main.c` registers `/dev/vsnd/pcm0p` and `/dev/vsnd/pcm0c` with `resmgr_attach` and the `iofunc` layer, served by a dispatch thread pool. A read or write that has to wait blocks its worker thread until the device delivers. (`nzeve/nzeved.c` shows the other pattern: it parks readers with `_RESMGR_NOREPLY` and replies when the next score lands.)

> **Bug 4.** On QNX, `ls -l`, `stat()` and `access()` reach your open handler. If open starts the stream, `ls` plays audio. Claim ownership on open, start on the first read or write, stop on the owner's close.
>
> **Bug 10.** `iofunc_unblock_default` replies `EINTR` at once. If your worker also replies, the client gets two replies. Track the blocked `rcvid`; in your own `io_unblock`, wake the worker and return `_RESMGR_NOREPLY`, so the worker sends the only reply.

Try it:

```
io-vsnd                 # daemonises itself
vsnd-tone -f 440 -s 3
```

## Step 8. Capture

RX works in reverse: queue empty periods, and the device fills them.

> **Bug 22.** QEMU buffers host input while nobody reads, then hands the backlog over in a burst at `START`. The first reader got audio 4 s old. The driver treats a burst closer than half a period apart as backlog and recycles it. That applies at first open only. After a stall recovery the burst is live audio, and dropping it lost 1.4 s of a feed.
>
> **Bug 17.** A device that goes silent must not hang a reader. After 1 s of silence the driver runs one stop and start recovery. If the silence returns, the reader gets `EIO`.

## Step 9. Prove it with a time code

A tone cannot tell fresh audio from stale or repeated audio. `tools/ramp_feed.py` feeds a private PulseAudio pipe source with a time code: every sample carries its own feed position. In the guest, record with `dd` and decode with `tools/gap_decode.py`. Every missing or repeated sample shows up with its position.

```
bash tools/gap_probe.sh
```

That probe found the last surprise of the build. At QEMU's default 10 ms audio timer, input reaches the guest about 3% slower than real time, and PulseAudio drops a second of it every 40 s or so. With `timer-period=2000`, 210 s arrived with no mid-stream loss; only 40 ms at the very start were missing. The driver's own counters were clean the whole time. Only an exact check could see it.

## Step 10. Put something on top

`nzeve/nzeved.c` is a second resource manager that reads `/dev/vsnd/pcm0c` continuously and serves anomaly scores at `/dev/nzeve`:

```
nzeved &
echo "enrol bearing 6" > /dev/nzeve
cat /dev/nzeve
```

You now have a sound card in a QNX guest and a machine that listens.

## Where to go next

- Add the virtio-snd jack and channel-map requests.
- Run more than one stream per direction, and two sample rates at once.
- Port the time-code test to your own driver. It will find something.
