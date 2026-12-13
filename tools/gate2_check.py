"""Gate 2 analysis: what the guest sent vs what the device and the host speaker path received.

1. wav backend: QEMU's wav output (mixing engine off) must equal vsnd-tone's PCM byte for byte.
2. Pulse monitor: the host sink recording must hold one continuous 440 Hz tone of about 3 s,
   with no dropouts (short-window level dips) and no clicks, dropped or repeated periods. For the
   latter, ONE phase-continuous sine (frequency refined) is fitted across the whole steady tone and
   the residual is measured per 20 ms block: a lost or repeated period shifts the phase of everything
   after it, so it shows up whether or not it falls on a block boundary. The detector is itself
   tested by cutting one 20 ms period out of the real recording at a block boundary.
3. Positive control: the stalled-writer recording must show exactly one gap.
Writes evidence/gate2/report.json and speaker_path.png (if matplotlib is present).
Exits non-zero if any threshold fails. Usage: python tools/gate2_check.py
"""
import json
import os
import struct
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "evidence", "gate2")
FS = 48000
rep = {}

# ---------- 1. bit-exact path ----------
sent = open(os.path.join(D, "wav_sent.raw"), "rb").read()
wav = open(os.path.join(D, "wav_device.wav"), "rb").read()
assert wav[:4] == b"RIFF" and wav[8:12] == b"WAVE"
fmt = wav.index(b"fmt ")
afmt, ch, sr, _, _, bits = struct.unpack("<HHIIHH", wav[fmt + 8:fmt + 24])
data = wav.index(b"data")
dlen = struct.unpack("<I", wav[data + 4:data + 8])[0]
body = wav[data + 8:data + 8 + dlen]
first_diff = next((i for i in range(min(len(sent), len(body))) if sent[i] != body[i]), None)
# The driver queues whole periods only, so a tail shorter than a period is padded with silence at close.
period = int(0.02 * FS) * 2
pad = (-len(sent)) % period
tail = body[len(sent):len(sent) + pad]
later = body[len(sent) + pad:]   # the same boot then runs the lifecycle tests (1-period, sub-period, unblock, reopen)
rep["wav_backend"] = {
    "format": {"audio_format": afmt, "channels": ch, "rate": sr, "bits": bits},
    "sent_bytes": len(sent), "device_bytes": len(body), "period_bytes": period,
    "expected_pad_bytes": pad, "pad_bytes_found": len(tail),
    "later_test_stream_bytes": len(later), "later_test_stream_whole_periods": len(later) % period == 0,
    "sent_prefix_identical": body[:len(sent)] == sent, "first_differing_byte": first_diff,
    "extra_bytes_all_zero": tail == bytes(len(tail)),
    "header_note": "QEMU 8.2 wav backend with the mixer off labels the header from audiodev defaults; "
                   "the data chunk is the guest stream as sent (48 kHz mono S16). Judged on samples only.",
    "pass": bool(body[:len(sent)] == sent and len(tail) == pad and tail == bytes(len(tail)) and bits == 16
                 and len(later) % period == 0),
}

# ---------- 2. speaker path ----------
x = np.frombuffer(open(os.path.join(D, "pa_monitor.raw"), "rb").read(), dtype="<i2").astype(np.float64) / 32768.0
ref = np.frombuffer(open(os.path.join(D, "pa_sent.raw"), "rb").read(), dtype="<i2").astype(np.float64) / 32768.0
win = int(0.005 * FS)                                   # 5 ms windows
nw = len(x) // win
rms = np.sqrt((x[:nw * win].reshape(nw, win) ** 2).mean(axis=1))
on = rms > 0.25 * rms.max()
idx = np.flatnonzero(on)
start, end = idx[0], idx[-1]
seg_on = on[start:end + 1]
gaps = []                                               # runs of quiet windows inside the tone
i = 0
while i < len(seg_on):
    if not seg_on[i]:
        j = i
        while j < len(seg_on) and not seg_on[j]:
            j += 1
        gaps.append({"at_s": round((start + i) * win / FS, 4), "ms": (j - i) * 5})
        i = j
    else:
        i += 1
tone = x[start * win:(end + 1) * win]
# Dominant frequency with parabolic interpolation on a Hann-windowed FFT of the steady middle.
mid = tone[len(tone) // 4: 3 * len(tone) // 4]
spec = np.abs(np.fft.rfft(mid * np.hanning(len(mid))))
k = int(np.argmax(spec[1:])) + 1
a, b, c = np.log(spec[k - 1:k + 2] + 1e-20)
f0 = (k + 0.5 * (a - c) / (a - 2 * b + c)) * FS / len(mid)
# Clicks, dropped or repeated periods: one global phase-continuous fit, residual per 20 ms block.
blk = int(0.02 * FS)
core = tone[int(0.02 * FS):-int(0.02 * FS)]           # skip the 10 ms fades


def global_fit(y, f_guess):
    t = np.arange(len(y)) / FS
    best = None
    for f in np.linspace(f_guess - 0.05, f_guess + 0.05, 101):   # refine: sample clocks may differ slightly
        A = np.stack([np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t), np.ones(len(y))], 1)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        e = float(np.mean((y - A @ coef) ** 2))
        if best is None or e < best[0]:
            best = (e, f, A @ coef)
    return best[1], best[2]


def block_residuals(y, f_guess):
    f, fit = global_fit(y, f_guess)
    level = np.sqrt(np.mean(y ** 2))
    r = [np.sqrt(np.mean((y[i:i + blk] - fit[i:i + blk]) ** 2)) / level for i in range(0, len(y) - blk + 1, blk)]
    return f, np.array(r)


f_fit, resid = block_residuals(core, f0)
# Detector self-test: remove one 20 ms period at a block boundary near the middle of the real recording.
cut_at = (len(core) // blk // 2) * blk
_, resid_cut = block_residuals(np.concatenate([core[:cut_at], core[cut_at + blk:]]), f0)
rep["speaker_path"] = {
    "recording_s": round(len(x) / FS, 3),
    "tone_start_s": round(start * win / FS, 3),
    "tone_duration_s": round((end - start + 1) * win / FS, 3),
    "sent_duration_s": round(len(ref) / FS, 3),
    "dominant_hz": round(float(f0), 3),
    "peak_level_fs": round(float(np.max(np.abs(tone))), 4),
    "sent_peak_fs": round(float(np.max(np.abs(ref))), 4),
    "gaps_inside_tone": gaps,
    "blocks_20ms": int(len(resid)),
    "fit_hz": round(float(f_fit), 4),
    "residual_median": round(float(np.median(resid)), 5),
    "residual_max": round(float(resid.max()), 5),
    "blocks_residual_over_5pct": int((resid > 0.05).sum()),
    "detector_selftest_one_period_cut": {
        "cut_at_s_into_core": round(cut_at / FS, 3),
        "residual_max": round(float(resid_cut.max()), 4),
        "blocks_over_5pct": int((resid_cut > 0.05).sum()),
    },
}
# ---------- 3. positive control: the writer stalls 300 ms mid-tone; the monitor must show a gap ----------
sp = os.path.join(D, "pa_stall_monitor.raw")
if os.path.exists(sp):
    z = np.frombuffer(open(sp, "rb").read(), dtype="<i2").astype(np.float64) / 32768.0
    nz = len(z) // win
    zr = np.sqrt((z[:nz * win].reshape(nz, win) ** 2).mean(axis=1))
    zon = zr > 0.25 * zr.max()
    zi = np.flatnonzero(zon)
    seg = zon[zi[0]:zi[-1] + 1]
    zgaps, i = [], 0
    while i < len(seg):
        if not seg[i]:
            j = i
            while j < len(seg) and not seg[j]:
                j += 1
            zgaps.append({"at_s": round((zi[0] + i) * win / FS, 4), "ms": (j - i) * 5})
            i = j
        else:
            i += 1
    rep["stall_control"] = {
        "span_s": round((zi[-1] - zi[0] + 1) * win / FS, 3),
        "gaps_inside_tone": zgaps,
        "note": "1 s of tone with a 300 ms writer stall halfway; expect one gap of roughly 300 ms minus the 160 ms queue",
    }

# ---------- verdicts ----------
sp, wb = rep["speaker_path"], rep["wav_backend"]
checks = {
    "wav: sent bytes arrive identical, tail is exactly the zero padding": wb["pass"],
    "speaker: dominant frequency within 0.5 Hz of 440": abs(sp["dominant_hz"] - 440.0) < 0.5,
    "speaker: tone duration within 30 ms of what was sent": abs(sp["tone_duration_s"] - sp["sent_duration_s"]) <= 0.03,
    "speaker: no gap of 5 ms or more inside the tone": not sp["gaps_inside_tone"],
    "speaker: no 20 ms block off the global sine by more than 5%": sp["blocks_residual_over_5pct"] == 0,
    "speaker: peak level within 5% of what was sent": abs(sp["peak_level_fs"] - sp["sent_peak_fs"]) <= 0.05 * sp["sent_peak_fs"],
    "detector: a cut 20 ms period is caught": sp["detector_selftest_one_period_cut"]["blocks_over_5pct"] > 0,
}
sc = rep.get("stall_control")
checks["stall control: exactly one gap, 50 to 300 ms"] = bool(sc) and len(sc["gaps_inside_tone"]) == 1 and 50 <= sc["gaps_inside_tone"][0]["ms"] <= 300
checks = {k: bool(v) for k, v in checks.items()}
rep["checks"] = checks
rep["pass"] = all(checks.values())

json.dump(rep, open(os.path.join(D, "report.json"), "w"), indent=2)
print(json.dumps(rep, indent=2))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(9, 5.2), facecolor="white")
    ts = np.arange(len(rms)) * win / FS
    ax[0].plot(ts, rms, color="#1f4e79", lw=1)
    ax[0].set_title("Host speaker path: level of the recorded sink monitor (5 ms windows)", fontsize=10)
    ax[0].set_xlabel("seconds"); ax[0].set_ylabel("RMS (full scale)")
    fr = np.fft.rfftfreq(len(mid), 1 / FS)
    ax[1].semilogy(fr, spec / spec.max(), color="#1f4e79", lw=0.8)
    ax[1].set_xlim(0, 4000)
    ax[1].set_title(f"Spectrum of the steady tone: peak {f0:.2f} Hz", fontsize=10)
    ax[1].set_xlabel("Hz"); ax[1].set_ylabel("relative")
    for a_ in ax:
        a_.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(D, "speaker_path.png"), dpi=130)
    print("plot:", os.path.join(D, "speaker_path.png"))
except Exception as e:  # plotting is a convenience, never a gate condition
    print("plot skipped:", e, file=sys.stderr)

for k, v in checks.items():
    print(("PASS  " if v else "FAIL  ") + k)
sys.exit(0 if rep["pass"] else 1)
