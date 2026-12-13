"""Time-code feed for the private pipe source: every 16 kHz mono S16 sample carries (n // 4) mod 65536 as int16,
where n is the stream sample index since start. The path with QEMU's input mixer off is bit-exact, so each sample
the guest reads tells exactly which moment of the feed it came from (wraps every 16.384 s).
Paced in real time. Writes the host monotonic start time to --t0file. Usage: python3 ramp_feed.py FIFO --total 60 --t0file f"""
import argparse
import os
import time

import numpy as np

FS = 16000
ap = argparse.ArgumentParser()
ap.add_argument("fifo")
ap.add_argument("--total", type=float, required=True)
ap.add_argument("--t0file", required=True)
ap.add_argument("--lead", type=float, default=0.04, help="seconds the writer may run ahead of real time")
ap.add_argument("--marker", type=float, default=-1.0, help="splice 200 ms of 1 kHz at this feed time")
a = ap.parse_args()
fd = os.open(a.fifo, os.O_WRONLY)
t0 = time.time()
open(a.t0file, "w").write(f"{t0:.6f}\n")
n, chunk = 0, 320                                      # 20 ms
end = int(a.total * FS)
while n < end:
    idx = np.arange(n, n + chunk, dtype=np.int64)
    vals = ((idx // 4) & 0xFFFF).astype(np.uint16).view(np.int16)
    if a.marker >= 0:
        m = (idx >= int(a.marker * FS)) & (idx < int(a.marker * FS) + FS // 5)
        if m.any():
            vals = vals.copy()
            vals[m] = (0.3 * 32767 * np.sin(2 * np.pi * 1000 * idx[m] / FS)).astype(np.int16)
    os.write(fd, vals.astype("<i2").tobytes())
    n += chunk
    ahead = n / FS - (time.time() - t0)
    if ahead > a.lead:
        time.sleep(ahead - a.lead)
os.close(fd)
