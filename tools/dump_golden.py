"""Dump parity vectors: quantised input, every golden int16 tensor, golden embedding, ONNX Runtime fp32 embedding.

Usage: python tools/dump_golden.py N   -> tests/vectors/clip{k}.{in,golden,emb,ort}
"""
import os
import pickle
import struct
import sys

import numpy as np
import onnxruntime as ort

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "nzc"))
import quant16 as Q16  # noqa: E402

n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
qp, prog = pickle.load(open(os.path.join(ROOT, "models", "mn04_prog16.pkl"), "rb"))
te = np.load(os.path.join(ROOT, "data", "mels", "test.npz"))
tr = np.load(os.path.join(ROOT, "data", "mels", "train.npz"))
import json
_worst = [r["file"] for r in json.load(open(os.path.join(ROOT, "results", "outliers.json")))["worst"]]
_trpos = {f: j for j, f in enumerate(tr["file_id"])}
_tepos = {f: j for j, f in enumerate(te["file_id"])}
sess = ort.InferenceSession(os.path.join(ROOT, "models", "mn04_fixed.onnx"), providers=["CPUExecutionProvider"])
inp = prog[0]["inp"][0]
sx = qp[inp][0]
out = os.path.join(ROOT, "tests", "vectors")
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(11)
picks = [("te", int(i)) for i in rng.choice(len(te["mel"]), n - len(_worst), replace=False)] + [("tr", _trpos[f]) if f in _trpos else ("te", _tepos[f]) for f in _worst]
for k, (src, i) in enumerate(picks):
    d = te if src == "te" else tr
    m = d["mel"][i].astype(np.float32)
    x16 = Q16.q16(m[None], sx)
    emb, env = Q16.run16(prog, x16, inp, keep=True)
    base = os.path.join(out, f"clip{k}")
    x16.astype("<i2").tofile(base + ".in")
    with open(base + ".golden", "wb") as f:
        for j, r in enumerate(prog):
            if r["kind"] == "gap_l2":
                continue
            t = env[r["out"]].astype("<i2").ravel()
            f.write(struct.pack("<ii", j, t.size))
            f.write(t.tobytes())
    emb.astype("<f4").tofile(base + ".emb")
    sess.run(None, {"logmel": m[None, None]})[0][0].astype("<f4").tofile(base + ".ort")
    print(os.path.basename(base), d["file_id"][i])
