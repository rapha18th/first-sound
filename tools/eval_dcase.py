"""DCASE anomaly-detection quality: ONNX Runtime fp32 against the Nzeve C 16x8 network.

Same cached log-mels go to both. Two scorers, both fitted the same way on each representation's own embeddings:
  whiten_knn  Injini's: PCA whitening to 128 dims on pooled healthy train embeddings, then per-machine cosine kNN
              (k=2) standardised by leave-one-out healthy scores.
  combined    the shipped Nzeve scorer (nzc/nz_scorer.Combined, mirrored by nzeve/score.c): max(whiten_knn z,
              residual z), residual = energy outside the whitener's 128-d subspace.
Writes results/dcase_parity_final.json.
"""
import json
import os
import subprocess
import sys

import numpy as np
import onnxruntime as ort
from sklearn.metrics import roc_auc_score, roc_curve


def pauc(y, s, max_fpr=0.1):
    """DCASE pAUC as the official DCASE Task 2 scorer computes it: sklearn roc_auc_score(max_fpr=0.1), McClish-standardised."""
    return float(roc_auc_score(y, s, max_fpr=max_fpr))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "third_party", "injini"))
from anomaly import KnnScorer, Whitener  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "nzc"))
from nz_scorer import Combined  # noqa: E402

NAMES = {0: "bearing", 1: "fan", 2: "gearbox", 3: "slider", 4: "ToyCar", 5: "ToyTrain", 6: "valve"}
tr = np.load(os.path.join(ROOT, "data", "mels", "train.npz"))
te = np.load(os.path.join(ROOT, "data", "mels", "test.npz"))
_ids, _cnt = np.unique(tr["machine"], return_counts=True)
MACHINES = {int(i): NAMES[int(i)] for i, c in zip(_ids, _cnt) if c >= 500 and i in set(te["machine"].tolist())}
print("machines with >= 500 train clips:", MACHINES, dict(zip(_ids.tolist(), _cnt.tolist())))
sel_tr = np.isin(tr["machine"], list(MACHINES))
sel_te = np.isin(te["machine"], list(MACHINES))
mels = np.concatenate([tr["mel"][sel_tr], te["mel"][sel_te]]).astype(np.float32)
n_tr = int(sel_tr.sum())
tmp = os.path.join(ROOT, "data", "eval_mels.f32")
mels.tofile(tmp)
N = len(mels)
print("clips", N, "train", n_tr)

# ORT fp32
sess = ort.InferenceSession(os.path.join(ROOT, "models", "mn04_fixed.onnx"), providers=["CPUExecutionProvider"])
E_ort = np.stack([sess.run(None, {"logmel": m[None, None]})[0][0] for m in mels])

# Nzeve C, 12 parallel shards in WSL
out = os.path.join(ROOT, "data", "eval_emb_c.f32")
wsl = lambda p: "/mnt/c/" + p.replace("\\", "/")[3:]
shard = (N + 11) // 12
cmd = ("set -e; cd $P; gcc -O3 -march=native -std=c99 -Inzeve tests/embed_batch.c nzeve/logmel.c "
       "nzeve/nz_model.c nzeve/nzrt.c -lm -o /tmp/embed_batch; pids=''; " +
       "".join(f"/tmp/embed_batch {wsl(tmp)} {wsl(out)}.{s} {s} {shard} & pids=\"$pids $!\"; " for s in range(0, N, shard)) +
       "for p in $pids; do wait $p; done")
env = dict(os.environ, MSYS_NO_PATHCONV="1")
script = os.path.join(ROOT, "data", "run_shards.sh")
NL = chr(10)
open(script, "w", newline=NL).write("#!/bin/bash" + NL + cmd.replace("; ", NL) + NL)
subprocess.run(["wsl", "-d", "Ubuntu-24.04", "-u", "qnx", "--", "bash", wsl(script)], check=True, env=env)
E_c = np.concatenate([np.fromfile(f"{out}.{s}", np.float32) for s in range(0, N, shard)]).reshape(N, 384)
for s in range(0, N, shard):
    os.remove(f"{out}.{s}")
cos = (E_c * E_ort).sum(1) / np.linalg.norm(E_c, axis=1) / np.linalg.norm(E_ort, axis=1)
print("embedding cos C vs ORT: min %.5f mean %.5f" % (cos.min(), cos.mean()))

np.save(os.path.join(ROOT, "results", "cos_per_clip.npy"), cos)
ids = np.concatenate([tr["file_id"][sel_tr], te["file_id"][sel_te]])
np.save(os.path.join(ROOT, "results", "eval_ids.npy"), ids)
np.save(os.path.join(ROOT, "models", "emb_c_train.npy"), E_c[:n_tr])
np.save(os.path.join(ROOT, "models", "emb_c_test.npy"), E_c[n_tr:])
res = {"clips": N, "cos_min": float(cos.min()), "cos_mean": float(cos.mean()),
       "cos_p1": float(np.percentile(cos, 1)), "cos_p5": float(np.percentile(cos, 5)), "cos_median": float(np.median(cos)),
       "cos_worst_file": str(np.concatenate([tr["file_id"][sel_tr], te["file_id"][sel_te]])[int(np.argmin(cos))]), "machines": {}}
mtr, mte = tr["machine"][sel_tr], te["machine"][sel_te]
lab, dom = te["label"][sel_te], te["domain"][sel_te]
for name, E in (("ort_fp32", E_ort), ("nzeve_c_16x8", E_c)):
    Etr, Ete = E[:n_tr], E[n_tr:]
    wh = Whitener(128).fit(Etr)
    for (mid, mname), scorer in [(m, sc) for m in MACHINES.items() for sc in ("whiten_knn", "combined")]:
        if scorer == "whiten_knn":
            s = KnnScorer(k=2).fit(wh.transform(Etr[mtr == mid])).score(wh.transform(Ete[mte == mid]))
        else:
            s = Combined(wh).fit(Etr[mtr == mid]).score(Ete[mte == mid])
        y, d = lab[mte == mid], dom[mte == mid]
        r = res["machines"].setdefault(mname, {}).setdefault(scorer, {})
        r[name] = {"auc_all": float(roc_auc_score(y, s)), "pauc": pauc(y, s),
                   "auc_source": float(roc_auc_score(y[d == 0], s[d == 0])) if len(set(y[d == 0])) > 1 else None,
                   "auc_target": float(roc_auc_score(y[d == 1], s[d == 1])) if len(set(y[d == 1])) > 1 else None}
        print(scorer, name, mname, {k: round(v, 4) if v else v for k, v in r[name].items()})
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
json.dump(res, open(os.path.join(ROOT, "results", "dcase_parity_final.json"), "w"), indent=2)
os.remove(tmp)
