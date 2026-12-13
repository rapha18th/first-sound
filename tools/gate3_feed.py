"""Gate 3 capture source: write a known 16 kHz mono S16 signal into the pipe source's FIFO, paced in real time.

Signal (saved to --out for the comparison):
  1.0 s silence, 4.0 s deterministic pseudo-random noise at about -12 dBFS (LCG, seed fixed),
  1.0 s of 1 kHz tone at -10 dBFS, 1.0 s silence.
Then silence continues, paced, until --tail seconds pass, so the source never runs dry while the guest records.
Usage: python3 gate3_feed.py --fifo /tmp/fs-pulse/vsndmic --out sent.raw [--tail 30]
"""
import argparse
import math
import os
import struct
import time

FS = 16000


def signal():
    out = [0] * FS                                    # 1 s silence
    x = 12345
    for _ in range(4 * FS):                           # 4 s PRN noise, uniform in +-0.25 FS
        x = (1103515245 * x + 12345) & 0x7FFFFFFF
        out.append(int(((x >> 8) / (1 << 23) - 0.5) * 0.5 * 32767))
    for i in range(FS):                               # 1 s of 1 kHz at -10 dBFS
        out.append(int(0.316 * 32767 * math.sin(2 * math.pi * 1000 * i / FS)))
    out += [0] * FS                                   # 1 s silence
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fifo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tail", type=float, default=30.0)
    a = ap.parse_args()
    sig = signal()
    pcm = struct.pack("<%dh" % len(sig), *sig)
    with open(a.out, "wb") as f:
        f.write(pcm)
    silence = bytes(640)
    fd = os.open(a.fifo, os.O_WRONLY)
    chunk = 640                                       # 20 ms at 16 kHz mono S16
    t0 = time.monotonic()
    n = 0
    total = len(pcm) + int(a.tail * FS * 2)
    while n < total:
        buf = pcm[n:n + chunk] if n < len(pcm) else silence
        if len(buf) < chunk:
            buf = buf + bytes(chunk - len(buf))
        os.write(fd, buf)
        n += chunk
        ahead = n / (FS * 2) - (time.monotonic() - t0)
        if ahead > 0.04:                              # keep at most 40 ms ahead of real time
            time.sleep(ahead - 0.04)
    os.close(fd)


if __name__ == "__main__":
    main()
