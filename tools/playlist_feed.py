"""Play a list of 16 kHz mono WAVs into the private pipe source, back to back, paced in real time, then silence.
Writes a JSON timeline (host wall-clock start of the feed, and each clip's start and end in feed seconds).
Usage: python3 playlist_feed.py FIFO TIMELINE.json [--tail S] clip1.wav clip2.wav ..."""
import argparse
import json
import os
import time

import numpy as np
import soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument("fifo")
ap.add_argument("timeline")
ap.add_argument("--tail", type=float, default=90.0)
ap.add_argument("clips", nargs="+")
a = ap.parse_args()
pcm, tl, pos = [], [], 0
for c in a.clips:
    y, sr = sf.read(c, dtype="int16")
    assert sr == 16000 and y.ndim == 1, c
    tl.append({"clip": os.path.basename(c), "start_s": pos / 16000, "end_s": (pos + len(y)) / 16000})
    pcm.append(y)
    pos += len(y)
data = np.concatenate(pcm + [np.zeros(int(a.tail * 16000), np.int16)]).astype("<i2").tobytes()
fd = os.open(a.fifo, os.O_WRONLY)
t0 = time.time()
json.dump({"feed_start_wall": t0, "tail_s": a.tail, "clips": tl}, open(a.timeline, "w"), indent=1)
n, chunk = 0, 640
LEAD = 1.0   # stay 1 s ahead (the FIFO holds 2 s): a feeder hiccup must never starve the pipe source
while n < len(data):
    os.write(fd, data[n:n + chunk])
    n += chunk
    ahead = n / 32000 - (time.time() - t0)
    if ahead > LEAD:
        time.sleep(ahead - LEAD)
os.close(fd)
