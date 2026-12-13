"""Weight-quantisation repair for nzc: per-channel int8 weights, then a learned rounding and empirical bias correction.

1. Adaptive rounding (a light AdaRound): for each output channel, flip rounding of the weights whose
   fractional part is near 0.5 when that lowers the layer's output error on calibration inputs.
   Solved in closed form per channel as a greedy pass over the Gram matrix of the inputs.
2. Bias correction: subtract the mean output shift the quantised weights still cause on calibration data.

Both run sequentially through the network, so each layer sees the inputs its quantised predecessors produce.
The result is a float W_hat (exactly representable on the int8 grid) and a corrected bias, which quant.py
then quantises with the same scales. """
from __future__ import annotations

import numpy as np

from ir import Graph, conv2d, hswish


def _cols(x, K, stride, pad, Cg, g):
    C, H, W = x.shape
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    Ho = (H + 2 * pad - K) // stride + 1
    Wo = (W + 2 * pad - K) // stride + 1
    xs = xp[g * Cg:(g + 1) * Cg]
    cols = np.empty((Cg * K * K, Ho * Wo), np.float64)
    r = 0
    for c in range(Cg):
        for i in range(K):
            for j in range(K):
                cols[r] = xs[c, i:i + stride * Ho:stride, j:j + stride * Wo:stride].ravel()
                r += 1
    return cols


def _scale(W, B, sx):
    a = np.abs(W.reshape(W.shape[0], -1)).max(axis=1)
    return np.maximum(np.maximum(a / 127.0, np.abs(B) / (sx * 2.0 ** 29)), 1e-12)


def adaround_channel(w, s, gram, n_pass=2):
    """w (n,), scale s, gram = sum over samples of x x^T (n,n). Choose floor/ceil per weight greedily to
    minimise (w_hat - w)^T gram (w_hat - w)."""
    lo = np.floor(w / s)
    frac = w / s - lo
    q = lo + (frac >= 0.5)
    q = np.clip(q, -127, 127)
    e = q * s - w
    ge = gram @ e
    for _ in range(n_pass):
        for i in np.argsort(-np.abs(frac - 0.5) * -1):  # most ambiguous first
            alt = lo[i] + (0 if q[i] > lo[i] else 1)
            if alt < -127 or alt > 127 or alt == q[i]:
                continue
            d = (alt - q[i]) * s
            # change in e^T G e when e_i += d
            delta = 2 * d * ge[i] + d * d * gram[i, i]
            if delta < 0:
                q[i] = alt
                e[i] += d
                ge += gram[:, i] * d
    return q * s


def repair(G: Graph, calib_mels, sx_of: dict, adaround: bool = True, qp: dict | None = None, act_bits: int = 8):
    """Returns {op_index: (W_hat, B_hat)} for every conv."""
    out = {}
    xs_fp = [m[None].astype(np.float64) for m in calib_mels]
    if qp is not None and act_bits != 8:
        raise ValueError("activation-aware repair fakes int8 only; for 16x8 pass qp=None (activations near fp32)")
    def fq(x, name):
        if qp is None or name not in qp:
            return x
        s_, z_ = qp[name]
        q = np.clip(np.sign(x / s_) * np.floor(np.abs(x / s_) + 0.5) + z_, -128, 127)
        return (q - z_) * s_
    xs_q = [fq(x.copy(), G.input) for x in xs_fp]   # inputs as the integer network sees them
    env_fp = [{G.input: x} for x in xs_fp]
    env_q = [{G.input: x} for x in xs_q]
    for k, op in enumerate(G.ops):
        if op.kind == "conv":
            a = op.attrs
            W, B = op.w["W"].astype(np.float64), op.w["B"].astype(np.float64)
            s = _scale(W, B, sx_of[op.inputs[0]])
            O, Cg, K, _ = W.shape
            Gp = a["group"]
            og = O // Gp
            W_hat = np.empty_like(W)
            for g in range(Gp):
                grams = None
                if adaround:
                    grams = np.zeros((Cg * K * K, Cg * K * K))
                    for env in env_q:
                        c = _cols(env[op.inputs[0]][0] if env[op.inputs[0]].ndim == 4 else env[op.inputs[0]],
                                  K, a["stride"], a["pad"], Cg, g)
                        grams += c @ c.T
                for oo in range(og):
                    o = g * og + oo
                    w = W[o].ravel()
                    if adaround:
                        W_hat[o] = adaround_channel(w, s[o], grams).reshape(W[o].shape)
                    else:
                        W_hat[o] = (np.clip(np.round(w / s[o]), -127, 127) * s[o]).reshape(W[o].shape)
            # empirical bias correction: target = fp layer on fp inputs, actual = quantised layer on repaired inputs
            diff = np.zeros(O)
            for ef, eq in zip(env_fp, env_q):
                yf = conv2d(_sq(ef[op.inputs[0]]), W, B, a["stride"], a["pad"], a["group"])
                yq = conv2d(_sq(eq[op.inputs[0]]), W_hat, B, a["stride"], a["pad"], a["group"])
                diff += (yq - yf).mean(axis=(1, 2))
            B_hat = B - diff / len(env_fp)
            out[k] = (W_hat.astype(np.float32), B_hat.astype(np.float32))
        # advance both environments one op
        for env, use_hat in ((env_fp, False), (env_q, True)):
            for e in env:
                y = _step(op, e, out.get(k) if use_hat else None, (lambda t: fq(t, op.output + "#pre")) if use_hat else None)
                e[op.output] = fq(y, op.output) if use_hat else y
    return out


def _sq(x):
    return x[0] if x.ndim == 4 else x


def _step(op, env, wb, pre=None):
    x = _sq(env[op.inputs[0]])
    if op.kind == "conv":
        W, B = wb if wb is not None else (op.w["W"], op.w["B"])
        y = conv2d(x, W, B, op.attrs["stride"], op.attrs["pad"], op.attrs["group"])
        if op.attrs["act"] == "relu":
            y = np.maximum(y, 0)
        elif op.attrs["act"] == "hswish":
            y = hswish(pre(y) if pre else y)
        return y
    if op.kind == "se":
        s = x.mean(axis=(1, 2))
        h = np.maximum(op.w["W1"] @ s + op.w["B1"], 0)
        z = op.w["W2"] @ h + op.w["B2"]
        return x * (1 / (1 + np.exp(-z)))[:, None, None]
    if op.kind == "add":
        return x + _sq(env[op.inputs[1]])
    v = x.mean(axis=(1, 2))
    return v / max(np.linalg.norm(v), 1e-12)
