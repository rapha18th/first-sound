"""Gate 4 live check: map each /dev/nzeve line to the exact audio it scored, and that audio to the playlist.
Inputs (in the evidence dir): live_timeline.json (clips in feed seconds, and the silent tail), live_scores.log
("<guest epoch s> seq=.. machine=.. score=.. state=.. enrolled=.. at=..").
Time base: the audio itself, no clocks. Every line carries at = the capture stream position (samples) at the end of
the window it describes; the window is the 10 s before it. The first no-audio line carries the position where audio
stopped, which is the end of the feed. So feed sample f sits at stream position f + S0, with
S0 = (stop position) - (samples fed). S0 counts audio captured before the feed began; a negative S0 means feed samples were lost. The check allows
|S0| <= 2 s: with QEMU's 2 ms audio timer the transport is whole to 0.04 s over 210 s (tools/gap_probe.sh); about
1 s of the head of the feed can still be lost while capture settles at start-up. (A wall-clock time base failed: the chain delivered audio held during driver
stalls late, never lost, so the guest heard the feed up to 10 s behind the feeder's schedule.)
Playlist: clips 0-5 enrol, clips 6-7 are a 20 s buffer (n5, n4 again) that absorbs the enrolment's start delay, then
held-out normals, anomalies, the whine, and normals again ("recovery").
Checks: the stream position accounts for every fed sample; enrolment completes (enrolled=6) before the held-out
normals start; at least 2 windows lie fully inside the whine; every one of them scores above every held-out normal
window; at least 2 windows lie fully inside the recovery normals, all below every whine window, the last one healthy.
Every held-out normal window must read healthy and every whine window abnormal. DCASE anomaly windows are reported,
not judged: bearing's DCASE AUC is about 0.6, so single anomalous clips need not outscore normals.
Usage: python3 gate4_live_check.py <evidence dir>"""
import json
import os
import re
import sys

SR, WIN = 16000, 10.0
D = sys.argv[1]
tl = json.load(open(os.path.join(D, "live_timeline.json")))
fed = round((tl["clips"][-1]["end_s"] + tl["tail_s"]) * SR)
cat = lambda c: "whine" if c.startswith("x0") else ("anomaly" if c.startswith("a") else "normal")
segs = []                                            # merge consecutive clips of one category into segments
seen_whine = False
for i, c in enumerate(tl["clips"]):
    k = "enrol" if i < 6 else ("buffer" if i < 8 else cat(c["clip"]))
    seen_whine = seen_whine or k == "whine"
    if k == "normal" and seen_whine:
        k = "recovery"
    if segs and segs[-1]["kind"] == k:
        segs[-1]["end_s"] = c["end_s"]
    else:
        segs.append({"kind": k, "start_s": c["start_s"], "end_s": c["end_s"]})

raw = []
for line in open(os.path.join(D, "live_scores.log")):
    m = re.match(r"(\d+) seq=(\d+) machine=(\S+) score=(\S+) state=(\S+) enrolled=(\d+) at=(\d+)", line.strip())
    if m:
        raw.append({"seq": int(m.group(2)), "score": float(m.group(4)), "state": m.group(5),
                    "enrolled": int(m.group(6)), "at": int(m.group(7))})
stop = next((l["at"] for l in raw if l["state"] == "no-audio"), None)
S0 = None if stop is None else stop - fed
lines = []
for l in raw:
    if S0 is None:
        break
    t = (l["at"] - S0) / SR                          # window end, in feed seconds
    seg = next((s["kind"] for s in segs if t - WIN >= s["start_s"] and t <= s["end_s"]), None)
    lines.append(dict(l, t=t, segment=seg))
by = lambda k: [l for l in lines if l["segment"] == k and l["enrolled"] == 6
                and l["state"] not in ("enrolling", "enrolled", "no-audio")]
normal, anomaly, whine, recovery = by("normal"), by("anomaly"), by("whine"), by("recovery")
enrolled_at = next((l["t"] for l in lines if l["state"] == "enrolled" and l["enrolled"] == 6), None)
held_start = next(s["start_s"] for s in segs if s["kind"] == "normal")
checks = {
    # The time-code probe (tools/gap_probe.sh) measured the transport whole to 0.04 s over 210 s; the live chain's
    # accounting lands within about 1 s either side (capture warm-up and the first-window edge). Windows are 10 s.
    "the stream position accounts for the feed to within 2 s (|S0| <= 2 s)":
        S0 is not None and abs(S0) <= 2 * SR,
    "enrolment completes with 6 windows before the held-out normals start":
        enrolled_at is not None and enrolled_at <= held_start,
    "at least 2 windows lie fully inside the whine": len(whine) >= 2,
    "every whine window scores above every held-out normal window": bool(whine) and bool(normal)
        and min(l["score"] for l in whine) > max(l["score"] for l in normal),
    "at least 2 recovery windows, all below every whine window, the last one healthy":
        len(recovery) >= 2 and bool(whine) and max(l["score"] for l in recovery) < min(l["score"] for l in whine)
        and recovery[-1]["state"] == "healthy",
    "every held-out normal window reads healthy": bool(normal) and all(l["state"] == "healthy" for l in normal),
    "every whine window reads abnormal": bool(whine) and all(l["state"] == "abnormal" for l in whine),
}
row = lambda l: (round(l["t"], 2), l["score"], l["state"])
rep = {"samples_fed": fed, "stop_position": stop, "S0_samples": S0, "segments": segs,
       "enrolled_at_feed_s": enrolled_at,
       "normal": [row(l) for l in normal], "anomaly": [row(l) for l in anomaly],
       "whine": [row(l) for l in whine], "recovery": [row(l) for l in recovery],
       "all_lines": [(l["seq"], round(l["t"], 2), l["score"], l["state"], l["segment"]) for l in lines],
       "checks": checks, "pass": all(checks.values())}
json.dump(rep, open(os.path.join(D, "live_report.json"), "w"), indent=1)
print(f"samples fed {fed}, audio stopped at stream position {stop}, S0 {S0} samples")
print(f"segments: {[(s['kind'], s['start_s'], s['end_s']) for s in segs]}")
print(f"enrolled at feed t = {enrolled_at} s; score lines {len(lines)}")
for k in ("normal", "anomaly", "whine", "recovery"):
    v = rep[k]
    if v:
        sc = [x[1] for x in v]
        print(f"{k:8s} windows {len(v):2d}  score min {min(sc):6.2f}  max {max(sc):6.2f}  states {sorted(set(x[2] for x in v))}")
for k, v in checks.items():
    print(("PASS  " if v else "FAIL  ") + k)
sys.exit(0 if rep["pass"] else 1)
