"""Gate 3 analysis by exact match. The feed (tools/ramp_feed.py) is known sample for sample:
    sample n = (n // 4) mod 65536 as int16, except n in [25.0 s, 25.2 s) = int16(0.3 * 32767 * sin(2 pi 1000 n / FS)).
Each recording is explained as a chain of segments, each an exact copy of the feed from some index. Any dropped,
repeated, reordered or fabricated sample ends a segment. Checks:
  first, marker, idle: one segment covering every sample (bit-exact), fresh (first sample 0 to 0.5 s after the
    read request); marker: the segment spans the marker, so all 3,200 marker samples matched exactly.
  slow reader: segments in increasing feed order; total gap 0.6 to 1.2 s (1 s stall minus the 160 ms ring).
  drops (io-vsnd -E): segments in increasing order; every gap exactly one period (320 samples); gaps = drops.
Exits non-zero if any check fails. Usage: python3 gate3_check.py <evidence dir>"""
import json
import os
import sys

import numpy as np

FS = 16000
WRAP = 65536 * 4
M0, M1 = int(25.0 * FS), int(25.0 * FS) + FS // 5
D = sys.argv[1]
times = {l.split()[0]: (float(l.split()[1]), float(l.split()[2])) for l in open(os.path.join(D, "g3_times.txt"))}


def feed(idx):
    idx = np.asarray(idx, dtype=np.int64)
    v = ((idx // 4) & 0xFFFF).astype(np.uint16).view(np.int16).astype(np.int64)
    m = (idx >= M0) & (idx < M1)
    v[m] = (0.3 * 32767 * np.sin(2 * np.pi * 1000 * idx[m] / FS)).astype(np.int16)
    return v


def segments(x, hint):
    """Greedy: at each position find the feed index whose continuation matches; extend while exact."""
    segs, i, n = [], 0, len(x)
    while i < n:
        v = int(np.int16(x[i]).view(np.uint16))
        best = None
        for o in range(4):
            cand = v * 4 + o
            cand += round((hint - cand) / WRAP) * WRAP
            look = min(16, n - i)
            if np.array_equal(x[i:i + look], feed(np.arange(cand, cand + look))):
                best = cand
                break
        if best is None:                                # a sample that matches nothing nearby: one-sample segment
            segs.append((i, 1, None))
            i += 1
            continue
        j, step = i, 4096
        while j < n:                                    # extend in blocks, then halve down to single samples
            k = min(j + step, n)
            if np.array_equal(x[j:k], feed(np.arange(best + (j - i), best + (k - i)))):
                j = k
            elif step > 1:
                step //= 2
            else:
                break
        segs.append((i, j - i, best))
        hint = best + (j - i)
        i = j
    return segs


rep, checks = {}, {}
for label in ("first", "marker", "idle", "slow", "restart", "drops"):
    if label not in times:
        continue
    x = np.fromfile(os.path.join(D, f"g3_{label}.raw"), "<i2").astype(np.int64)
    t_req = times[label][0]
    segs = segments(x, int(t_req * FS))
    good = [s for s in segs if s[2] is not None]
    r = {"samples": int(len(x)), "segments": len(segs),
         "segment_list": [{"at": s[0], "len": s[1], "feed_s": None if s[2] is None else round(s[2] / FS, 5)} for s in segs[:12]]}
    if good:
        r["first_sample_feed_s"] = round(good[0][2] / FS, 4)
        r["first_sample_minus_request_s"] = round(good[0][2] / FS - t_req, 3)
    ordered = all(a[2] is not None and b[2] is not None and b[2] >= a[2] + a[1] for a, b in zip(segs, segs[1:]))
    gaps = [b[2] - (a[2] + a[1]) for a, b in zip(segs, segs[1:]) if a[2] is not None and b[2] is not None]
    r["gaps_samples"] = gaps[:20]
    expected_n = {"first": 48000, "marker": 64000, "idle": 48000, "slow": 32000, "drops": 48000}.get(label)
    if expected_n is not None:
        checks[f"{label}: full length ({expected_n} samples)"] = len(x) == expected_n
    if label in ("first", "marker", "idle"):
        checks[f"{label}: bit-exact, one segment covering all {len(x)} samples"] = len(segs) == 1 and segs[0][2] is not None
        checks[f"{label}: fresh (first sample 0 to 0.5 s after the read request)"] = bool(good) and 0 <= good[0][2] / FS - t_req <= 0.5
        if label == "marker":
            covers = bool(good) and good[0][2] <= M0 and good[0][2] + good[0][1] >= M1
            checks["marker: all 3,200 marker samples (1 kHz sine at 25.0 s) matched exactly in place"] = covers and len(segs) == 1
    elif label == "slow":
        total = sum(gaps) / FS
        r["gap_total_s"] = round(total, 3)
        checks["slow reader: every segment exact and in increasing feed order (no reorder, no repeat)"] = ordered and all(s[2] is not None for s in segs)
        checks["slow reader: total gap 0.6 to 1.2 s (1 s stall minus the 160 ms ring)"] = 0.6 <= total <= 1.2
    elif label == "restart":
        rec_ = int(open(os.path.join(D, "g3_restart_recoveries.txt")).read().strip())
        r["recoveries"] = rec_
        big = [g_ for g_ in gaps if g_ > 320]
        # Observation only: after a driver restart mid-capture QEMU 8.2 may deliver silence, stale bursts or replayed
        # periods. Negative gaps are replays (audio delivered twice). The driver cannot detect replayed content; the
        # time code can. Recorded, not judged.
        r["observation"] = {"in_order": ordered, "replayed_samples": int(-sum(g_ for g_ in gaps if g_ < 0)),
                            "skipped_samples": int(sum(g_ for g_ in gaps if g_ > 0))}
    elif label == "drops":
        expected_drops = int(open(os.path.join(D, "g3_drops_delta.txt")).read().strip())
        r["drops_counted_by_driver"] = expected_drops
        checks["drops: every segment exact and in increasing feed order (a failed period never reorders audio)"] = ordered and all(s[2] is not None for s in segs)
        checks["drops: every gap is exactly one period (320 samples)"] = bool(gaps) and all(g_ == 320 for g_ in gaps)
        # The counter is read just before and just after the read, so its window is a few ms wider than the read:
        # a period that fails just before attach or just after detach is a real drop the reader never sees.
        checks["drops: the driver counted every gap (gaps <= drops <= gaps + 2)"] = len(gaps) <= expected_drops <= len(gaps) + 2
        checks["drops: fresh on its own boot (first sample 0 to 0.5 s after the read request)"] = bool(good) and 0 <= good[0][2] / FS - t_req <= 0.5
    rep[label] = r

checks = {k: bool(v) for k, v in checks.items()}
rep["checks"] = checks
rep["pass"] = all(checks.values())
json.dump(rep, open(os.path.join(D, "g3_report.json"), "w"), indent=2)
for label in rep:
    if label not in ("checks", "pass"):
        print(label, {k: v for k, v in rep[label].items() if k != "segment_list"})
for k, v in checks.items():
    print(("PASS  " if v else "FAIL  ") + k)
sys.exit(0 if rep["pass"] else 1)
