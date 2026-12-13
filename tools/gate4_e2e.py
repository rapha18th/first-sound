"""Gate 4, part 2: end-to-end WAV -> score on QNX, against the same C on the host and the Python reference chain
(Injini front end -> quant16 golden -> nzc/nz_scorer.Combined: whitened kNN plus residual, max).
Enrol: 6 normal bearing clips (DCASE test, section 00, source). Score: 2 normal and 4 anomalous at 16 kHz, the same
normals and 2 anomalies resampled to 48 kHz (scipy resample_poly), and a normal clip with a strong added whine.
Checks: QNX output == host C output, byte for byte; |C - Python| < 1e-6 for every clip. Needs the guest's e2e binary;
runs it over ssh with the WAVs copied to /data/w. Writes evidence/gate4/e2e.json. Exit non-zero on failure.
Usage: python tools/gate4_e2e.py   (the guest must be up: tools/vm_boot.sh)"""
import json
import os
import pickle
import subprocess
import sys

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "nzc"))
sys.path.insert(0, os.path.join(ROOT, "third_party", "injini"))
import features as F  # noqa: E402
import quant16 as Q16  # noqa: E402
from anomaly import Whitener  # noqa: E402
from nz_scorer import Combined  # noqa: E402

OUT = os.path.join(ROOT, "evidence", "gate4")
os.makedirs(OUT, exist_ok=True)
F.MEL_MATRIX_PATH = os.path.join(ROOT, "models", "mel_kaldi_128x513.npy")
qp, prog = pickle.load(open(os.path.join(ROOT, "models", "mn04_prog16.pkl"), "rb"))
inp = prog[0]["inp"][0]
w = np.load(os.path.join(ROOT, "models", "whitener.npy"), allow_pickle=True).item()
wh = Whitener(128)
wh.mean_, wh.W_ = w["mean"], w["W"]

ENROL = [f"n{i}_16k.wav" for i in range(6)]
SCORE = ["n6_16k.wav", "n7_16k.wav", "a0_16k.wav", "a1_16k.wav", "a2_16k.wav", "a3_16k.wav",
         "n6_48k.wav", "n7_48k.wav", "a0_48k.wav", "a1_48k.wav", "x0_whine_16k.wav"]
FILES = ENROL + SCORE
WSL = ["wsl", "-d", "Ubuntu-24.04", "-u", "qnx", "--"]
ENV = dict(os.environ, MSYS_NO_PATHCONV="1")


def emb(path):
    y, sr = sf.read(path, dtype="float32")
    m = F.logmel(F.resample_linear(y, sr, F.SR), fixed=True)
    return Q16.run16(prog, Q16.q16(m[None], qp[inp][0]), inp).astype(np.float64)


def parse(text):
    out = {}
    for line in text.strip().splitlines():
        p, v = line.split()
        out[os.path.basename(p)] = v
    return out


X = np.stack([emb(os.path.join(ROOT, "data", "gate4", f)) for f in FILES])
py = Combined(wh).fit(X[:len(ENROL)]).score(X[len(ENROL):])
py = {f: float(s) for f, s in zip(SCORE, py)}

# host C
wsl_root = "$P"
host_cmd = ("cd " + wsl_root + " && gcc -O2 -std=c99 -Wall -Wextra -Inzeve tests/test_e2e.c nzeve/logmel.c nzeve/wav.c "
            "nzeve/nz_model.c nzeve/nzrt.c nzeve/score.c -lm -o /tmp/e2e_host && /tmp/e2e_host 6 "
            + " ".join("data/gate4/" + f for f in FILES))
host = parse(subprocess.run(WSL + ["bash", "-c", host_cmd], capture_output=True, text=True, env=ENV).stdout)

# QNX: copy the WAVs, run the guest's e2e
ssh = wsl_root + "/tools/vm_ssh.sh"
subprocess.run(WSL + ["bash", ssh, "rm -rf /data/w; mkdir -p /data/w"], capture_output=True, env=ENV)
for f in FILES:
    with open(os.path.join(ROOT, "data", "gate4", f), "rb") as fh:
        subprocess.run(WSL + ["bash", ssh, f"cat > /data/w/{f}"], stdin=fh, capture_output=True, env=ENV)
q = subprocess.run(WSL + ["bash", ssh, "e2e 6 " + " ".join("/data/w/" + f for f in FILES) + "; rm -rf /data/w"],
                   capture_output=True, text=True, env=ENV)
qnx = parse(q.stdout)

rows, checks = [], {}
for f in SCORE:
    d = abs(float(qnx.get(f, "nan")) - py[f]) if f in qnx else float("nan")
    rows.append({"clip": f, "qnx": qnx.get(f), "host_c": host.get(f), "python": round(py[f], 9), "abs_c_minus_py": d})
checks["every clip scored on QNX"] = len(qnx) == len(SCORE)
checks["QNX output identical to host C, byte for byte"] = all(qnx.get(f) == host.get(f) for f in SCORE)
checks["|C - Python| < 1e-6 for every clip (16 kHz, 48 kHz, whine)"] = all(r["abs_c_minus_py"] < 1e-6 for r in rows)
checks["the gross anomaly (whine) scores above every normal clip"] = (
    float(qnx["x0_whine_16k.wav"]) > max(float(qnx[f]) for f in SCORE if f.startswith("n")))
checks = {k: bool(v) for k, v in checks.items()}
rep = {"enrolled": ENROL, "rows": rows, "checks": checks, "pass": all(checks.values()), "qnx_stderr": q.stderr[-500:]}
json.dump(rep, open(os.path.join(OUT, "e2e.json"), "w"), indent=2)
for r in rows:
    print(f"{r['clip']:18s} qnx {r['qnx']}  host {r['host_c']}  py {r['python']:.9f}  |C-Py| {r['abs_c_minus_py']:.2e}")
for k, v in checks.items():
    print(("PASS  " if v else "FAIL  ") + k)
sys.exit(0 if rep["pass"] else 1)
