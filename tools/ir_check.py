"""fp32 IR executor (nzc/ir.py) against ONNX Runtime fp32, 32 random test clips. Writes results/ir_vs_ort.json."""
import json, os, sys
import numpy as np, onnxruntime as ort
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "nzc"))
import ir
G = ir.lower(os.path.join(ROOT, "models", "mn04_folded.onnx"))
s = ort.InferenceSession(os.path.join(ROOT, "models", "mn04_fixed.onnx"), providers=["CPUExecutionProvider"])
te = np.load(os.path.join(ROOT, "data", "mels", "test.npz"))
idx = np.random.default_rng(21).choice(len(te["mel"]), 32, replace=False)
err, cos = [], []
for i in idx:
    m = te["mel"][i].astype(np.float32)
    a, b = ir.run_fp32(G, m), s.run(None, {"logmel": m[None, None]})[0][0]
    err.append(float(np.abs(a - b).max())); cos.append(float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))
r = {"clips": len(idx), "max_abs_err": max(err), "cos_min": min(cos), "ops": len(G.ops)}
json.dump(r, open(os.path.join(ROOT, "results", "ir_vs_ort.json"), "w"), indent=2); print(r)
