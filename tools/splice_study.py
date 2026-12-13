"""Why did one live window over the n4 -> n6 join score 8.03 (a review finding from Gate 4)?
Python reference chain (same as tools/gate4_e2e.py). Enrol the six enrolment clips, then score 10 s windows built
from the playlist clips: pure clips, the live window's exact mix (7.7 s of n4, 2.3 s of n6), the same mix with n6
scaled to n4's level, and control joins. Prints kNN z and residual z separately.
Writes evidence/gate4/splice_study.json."""
import json
import os
import pickle
import sys

import numpy as np
import soundfile as sf

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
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
SR = 16000
D = os.path.join(ROOT, "data", "gate4")
clip = {c: sf.read(os.path.join(D, f"{c}_16k.wav"), dtype="float32")[0] for c in
        ["n0", "n1", "n2", "n3", "n4", "n5", "n6", "n7"]}


def emb(y):
    m = F.logmel(y, fixed=True)
    return Q16.run16(prog, Q16.q16(m[None], qp[inp][0]), inp).astype(np.float64)


def rms(y):
    return float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))


def mix(a, b, sec_b):
    nb = int(sec_b * SR)
    return np.concatenate([clip[a][len(clip[a]) - (10 * SR - nb):], clip[b][:nb]])


sc = Combined(wh).fit(np.stack([emb(clip[f"n{i}"]) for i in range(6)]))
n6q = clip["n6"] * (rms(clip["n4"][-2 * SR:]) / rms(clip["n6"][:2 * SR]))
cases = {
    "n4 alone": clip["n4"],
    "n6 alone": clip["n6"],
    "n7 alone": clip["n7"],
    "live window: 7.7 s n4 + 2.3 s n6": mix("n4", "n6", 2.3),
    "same, n6 scaled to n4's level": np.concatenate([clip["n4"][-int(7.7 * SR):], n6q[:int(2.3 * SR)]]),
    "5 s n4 + 5 s n6": mix("n4", "n6", 5.0),
    "control: 7.7 s n5 + 2.3 s n4": mix("n5", "n4", 2.3),
    "control: 7.7 s n7 + 2.3 s n6": mix("n7", "n6", 2.3),
    "control: 7.7 s n6 + 2.3 s n7": mix("n6", "n7", 2.3),
}
E = np.stack([emb(y) for y in cases.values()])
knn = sc.knn.score(wh.transform(E))
res = sc.res.score(E)
out = []
for (name, y), k, r in zip(cases.items(), knn, res):
    out.append({"window": name, "knn_z": round(float(k), 3), "residual_z": round(float(r), 3),
                "score": round(float(max(k, r)), 3), "rms": round(rms(y), 5)})
    print(f"{name:36s} kNN {k:7.2f}  residual {r:7.2f}  score {max(k, r):7.2f}  rms {rms(y):.5f}")
json.dump(out, open(os.path.join(ROOT, "evidence", "gate4", "splice_study.json"), "w"), indent=1)
