"""Decode a guest recording of tools/ramp_feed.py's time code and list every gap in feed time.
Each sample carries (n // 4) mod 65536; within a run of the code the feed index n advances 1 per sample.
Usage: python3 gap_decode.py REC.raw TOTAL_S"""
import sys

import numpy as np

FS = 16000
x = np.fromfile(sys.argv[1], dtype="<i2")
total = float(sys.argv[2])
code = x.view(np.uint16).astype(np.int64)
# the feed is preceded and followed by silence (code 0 runs); find the coded span
nz = np.flatnonzero(code)
if len(nz) == 0:
    sys.exit("no time code in the recording")
a, b = max(nz[0] - 4, 0), nz[-1] + 1
c = code[a:b]
# unwrap the 16-bit counter: steps are 0 or +1 except across gaps
d = np.diff(c)
d = np.where(d < -32768, d + 65536, d)
d = np.where(d > 32768, d - 65536, d)
feed_q = np.concatenate([[c[0]], c[0] + np.cumsum(d)])   # feed index // 4, unwrapped
gaps = []
for i in np.flatnonzero((d != 0) & (d != 1)):
    lost_q = d[i] - 1   # quarter-indices skipped (negative: repeated or reordered audio)
    gaps.append((feed_q[i] * 4 / FS, lost_q * 4))
fed_q = int(total * FS) // 4
got = len(c)
first, last = feed_q[0] * 4 / FS, feed_q[-1] * 4 / FS
print(f"recorded samples in the coded span {got}, feed covered {first:.3f} s to {last:.3f} s of {total:.0f} s")
print(f"samples missing inside the span: {int((feed_q[-1] - feed_q[0]) * 4 + 4 - got)}")
print(f"head missing (before the first coded sample): {first:.3f} s; tail missing: {total - last - 4 / FS:.3f} s")
print(f"gaps: {len(gaps)}")
for t, n in gaps[:60]:
    print(f"  at feed t = {t:8.3f} s  {'lost' if n > 0 else 'REPEAT'} {abs(n):7d} samples ({abs(n) / FS:.3f} s)")
