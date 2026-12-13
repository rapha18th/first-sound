"""End-to-end parity: the C chain (tests/test_e2e.c) against the same chain in Python
(Injini front end -> quant16 golden -> nzc/nz_scorer.Combined: whitened kNN plus residual, max). Writes results/e2e.json and results/e2e.log."""
import glob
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

F.MEL_MATRIX_PATH = os.path.join(ROOT, "models", "mel_kaldi_128x513.npy")
qp, prog = pickle.load(open(os.path.join(ROOT, "models", "mn04_prog16.pkl"), "rb"))
inp = prog[0]["inp"][0]
w = np.load(os.path.join(ROOT, "models", "whitener.npy"), allow_pickle=True).item()
wh = Whitener(128)
wh.mean_, wh.W_ = w["mean"], w["W"]
wavs = sorted(glob.glob(os.path.join(ROOT, "data", "wavs", "*.wav")))
E = 6


def emb(path):
    y, sr = sf.read(path, dtype="float32")
    m = F.logmel(F.resample_linear(y, sr, F.SR), fixed=True)
    return Q16.run16(prog, Q16.q16(m[None], qp[inp][0]), inp).astype(np.float64)


X = np.stack([emb(p) for p in wavs])
py = Combined(wh).fit(X[:E]).score(X[E:])
rel = [os.path.relpath(p, ROOT).replace("\\", "/") for p in wavs]
script = os.path.join(ROOT, "data", "run_e2e.sh")
open(script, "w", newline="\n").write(
    "#!/bin/bash\nset -e\ncd $P\n"
    "gcc -O2 -std=c99 -Wall -Wextra -Inzeve tests/test_e2e.c nzeve/logmel.c nzeve/wav.c nzeve/nz_model.c nzeve/nzrt.c nzeve/score.c -lm -o /tmp/e2e\n"
    f"/tmp/e2e {E} " + " ".join(rel) + "\n")
out = subprocess.run(["wsl", "-d", "Ubuntu-24.04", "-u", "qnx", "--", "bash", "$P/data/run_e2e.sh"],
                     capture_output=True, text=True, env=dict(os.environ, MSYS_NO_PATHCONV="1"))
c = np.array([float(l.split()[1]) for l in out.stdout.strip().splitlines()])
d = np.abs(c - py)
r = {"enrolled": E, "scored": len(c), "max_abs_diff": float(d.max()), "scores_c": c.tolist(), "scores_py": py.tolist()}
json.dump(r, open(os.path.join(ROOT, "results", "e2e.json"), "w"), indent=2)
open(os.path.join(ROOT, "results", "e2e.log"), "w").write(out.stdout + out.stderr)
print(f"end-to-end WAV -> score: {len(c)} scored after {E} enrolled, max |C - Python| = {d.max():.3e}")
