# First Sound

A virtio-snd audio driver for QNX 8.0, and an engine that listens with it.

A QNX 8.0 guest built with `mkqnximage` for QEMU has no driver for QEMU's virtio-sound device: PCI device `1af4:1059` sits unclaimed. First Sound claims it. `io-vsnd` is a QNX resource manager built on the PCI server library (`libpci`): it finds the device, negotiates virtio 1.x, and serves playback and capture at `/dev/vsnd/pcm0p` and `/dev/vsnd/pcm0c`.

On top of it runs Nzeve ("ear" in Shona). It is an acoustic anomaly detector: a MobileNetV3 quantised to W8A16 (INT8 weights, INT16 activations) and compiled to plain C. It listens to a machine through `/dev/vsnd/pcm0c`, learns what healthy sounds like, and publishes a score every hop at `/dev/nzeve`. A worn bearing or a slipping belt shows up as a number that climbs.

```
$ cat /dev/nzeve
seq=19 machine=bearing score=2.44 state=healthy enrolled=6 at=1434624
seq=48 machine=bearing score=37.67 state=abnormal enrolled=6 at=2457600
```

## How it fits together

![First Sound on QNX 8.0: io-vsnd and nzeved as processes on the Neutrino software bus, io-vsnd driving QEMU's virtio-sound-pci](docs/architecture.svg)

Both programs are ordinary QNX processes on the microkernel's message-passing bus. `io-vsnd` owns the virtio-sound device: DMA buffers in named physical shared memory, an INTx interrupt thread, and four virtqueues. Any program reaches it with `read()` and `write()` on `/dev/vsnd`. `nzeved` is one such program: it reads `pcm0c`, scores each 10 s window, and serves the result at `/dev/nzeve`.

## What is in the box

| Path | What it is |
|---|---|
| `driver/` | `io-vsnd`: virtio-pci transport, virtqueues, PCM control, playback and capture, resource manager (`main.c`, `vsnd.c`, `virtio_pci.c`) |
| `nzeve/` | Nzeve runtime: log-mel front end, the W8A16 network as generated C, the scorer, and `nzeved`, the `/dev/nzeve` resource manager |
| `nzc/` | The compiler that turns the ONNX model into bit-exact integer C (`ir.py`, `quant16.py`, `emit.py`) and the Python reference scorer |
| `tests/` | Parity, front end, scorer and end-to-end tests that run on QNX and on the host |
| `tools/` | Build, boot and test scripts, including the gate suites below |
| `codelab/` | A step-by-step codelab: write a virtio-snd driver for QNX 8.0 |

## QNX-specific code to look at

- `driver/main.c`: `resmgr_attach` and `iofunc` handlers on a dispatch thread pool. A read or write that must wait blocks its worker thread; `io_unblock` wakes that worker and returns `_RESMGR_NOREPLY`, so Ctrl-C frees a blocked client with exactly one reply.
- `driver/virtio_pci.c`: `pci_device_find`, `pci_device_attach`, the virtio capability walk, `mmap_device_memory`, and DMA buffers as named shared-memory objects (`shm_open` plus `shm_ctl` with `SHMCTL_ANON | SHMCTL_PHYS`), so a killed driver can never leave the device writing into freed memory.
- `driver/vsnd.c`: the PCM state machine, `InterruptAttachEvent` with an interrupt thread at `SCHED_FIFO`, capture stall recovery.
- `nzeve/nzeved.c`: a second resource manager. Readers park until the next score, `io_unblock` checks `MsgInfo` for `_NTO_MI_UNBLOCK_REQ`; `O_NONBLOCK` gets `EAGAIN`; a full house gets `EBUSY`; `echo "enrol bearing 6" > /dev/nzeve` starts learning.

## Build and run

Tested with:

- QNX SDP 8.0 (Build 141), QNX Everywhere non-commercial licence
- Target: QEMU 8.2.2 x86_64 under KVM (WSL2 Ubuntu 24.04), `-device virtio-sound-pci`
- Toolchain: `qcc -Vgcc_ntox86_64`, gcc 12 in SDP 8.0

```
source ~/qnx800/qnxsdp-env.sh
make TARGET=x86_64            # build/x86_64/io-vsnd, nzeved, parity, e2e, vsnd-tone, nzeve-probe
bash tools/mkvm.sh            # mkqnximage guest with the binaries in /system/bin
bash tools/vm_boot.sh         # boots QEMU with virtio-sound-pci; ssh on localhost:2222
```

On the guest:

```
io-vsnd                       # finds the device, logs "vsnd: ready at /dev/vsnd", then runs as a daemon
vsnd-tone -f 440 -s 3         # a 3 s tone through the host speaker
nzeved &                      # listens on /dev/vsnd/pcm0c
echo "enrol bearing 6" > /dev/nzeve
cat /dev/nzeve
```

`/dev/vsnd/pcm0c` carries whatever QEMU's audio backend records. With `tools/vm_boot.sh` (`AUDIO=pa`) that is the host's default microphone through WSLg PulseAudio. With `AUDIO=local` it is a private PulseAudio pipe source that `tools/playlist_feed.py` fills with WAV files, which is how the tests and the demo feed machine recordings: play healthy audio while `enrol` runs, then anything else.

Log in with `ssh -p 2222 root@localhost` (key from `mkvm.sh`), or `bash tools/vm_ssh.sh 'command'`.

`tools/vm_boot.sh` sets QEMU's audio `timer-period` to 2 ms. At the default 10 ms, QEMU 8.2 hands input to the guest about 3% slower than real time and PulseAudio drops a second of it every 40 s or so. A time-code probe (`tools/gap_probe.sh`) found this.

## How we know it works

Every gate ran as a script with a checker, and each was audited by an independent model before it counted as passed.

- **Playback** (`tools/gate2.sh`): with QEMU's WAV backend the bytes that leave the guest match the bytes the driver was given. A blind listening test counted beeps correctly.
- **Capture** (`tools/gate3.sh`): a time-coded feed, where every sample encodes its own position, is checked sample by sample in the guest. Killing the driver mid-capture is tested both ways (`tools/kill_torture.sh`).
- **The model** (`tools/gate4_parity.sh`, `tools/gate4_e2e.py`): the INT8 network in C matches the golden integer model bit for bit on 64 clips, on QNX. WAV to score, QNX and host agree exactly and match Python to 4.4e-10, at 16 kHz and 48 kHz.
- **Quality** (`tools/eval_dcase.py`): on 3,100 DCASE clips of three machine types (bearing, fan, gearbox), the W8A16 build keeps the fp32 model's AUC within 0.005 per machine type. The shipped scorer adds a residual detector for gross faults, and that costs subtle-fault accuracy: pAUC is 0.498 on bearing and 0.489 on fan, near chance. Nzeve is built to catch a failing part that changes the sound.
- **Live** (`tools/gate4_live.sh`): a playlist of normal, anomalous and faulty audio goes through PulseAudio into the guest. `nzeved` enrols on the normals. Held-out normals read healthy (below 4), the whine drives the score past 20 to abnormal, and it falls back to healthy when the machine recovers. The test playlist joins clips from different recordings; a window that straddles a join can score high, and the checks use only windows that lie inside one clip.

We report correctness only. The QNX licence asks that we publish no performance or timing figures for QNX itself.

## Credits

- The embedder is a MobileNetV3 from EfficientAT (Florian Schmid et al., MIT licence), fine-tuned in our Injini project.
- Evaluation audio comes from the DCASE Task 2 machine sound datasets. No audio is shipped here; `tools/cache_mels.py` reads the published parquet shards.

## Licence

Apache-2.0. See `LICENSE`.
