"""nzc 16x8 mode: int16 symmetric activations, int8 per-channel weights, int64 accumulators.

Ops (mirrored in nzeve/nzrt16.c):
  conv     acc = b + sum w*x (x symmetric, zp 0); y = clamp(mbqm(acc, M[c]))       act none/relu
           hswish: p = clamp(mbqm(acc, Mp[c])) in pre scale; t = clamp(p + three, 0, six);
                   y = clamp(mbqm(rshift_round(p*t, k), Mh))  with k chosen at compile time
  se       mean (int16) -> int8 qm -> int8 FC1 relu -> int8 FC2 logit -> Q15 sigmoid LUT gate;
           y = clamp(mbqm(x * gate, Mo))
  add      y = clamp(rdbpot(mbqm(a<<15, Ma) + mbqm(b<<15, Mb), 15))
  gap_l2   float head
"""
from __future__ import annotations

import numpy as np

from ir import Graph, hswish
from quant import QMAX, QMIN, conv2d_int, deq, fp32_trace, quantize_multiplier, rdbpot, qparams, quant

Q16 = 32767
X_LIM = (1 << 32) - 1  # |x| bound that keeps x * m0 inside int64


def mbqm(x, m0, shift):
    """Single-rounding 64-bit requantisation: round(x * m0 * 2^(shift - 31)), half away from zero, clamped to int32.
    x is saturated to +-(2^32 - 1), so x * m0 (m0 < 2^31) fits int64. The rounding shift e = 31 - shift is
    asserted in [1, 62] at build time for live channels; e >= 63 only occurs for dead channels and is exact here.
    Mirrored in nzrt.c nz_mbqm."""
    x = np.clip(np.asarray(x, np.int64), -X_LIM, X_LIM)
    p = x * np.int64(m0)
    e = 31 - int(shift)
    assert e >= 1, "left-shifting requant is not supported"
    if e >= 64:
        r = np.zeros_like(p)
    elif e == 63:      # |p| < 2^63: the quotient is in (-1, 1); half away from zero rounds |p| >= 2^62 to +-1
        r = np.where(p >= (1 << 62), 1, np.where(p <= -(1 << 62), -1, 0)).astype(np.int64)
    else:
        r = rdbpot(p, e)
    return np.clip(r, -(1 << 31), (1 << 31) - 1)


def q16(x, s):
    v = np.nan_to_num(np.asarray(x, np.float64) / s, nan=0.0, posinf=Q16, neginf=-Q16)
    v = np.clip(v, -Q16 - 1.0, Q16 + 1.0)
    r = np.sign(v) * np.floor(np.abs(v) + 0.5)
    return np.clip(r, -Q16, Q16).astype(np.int16)


def calibrate16(G: Graph, mels, pct: float = 99.995) -> dict:
    """Symmetric int16 scales for trunk tensors; asymmetric int8 for SE internals."""
    amax, lo, hi = {}, {}, {}
    for m in mels:
        for k, v in fp32_trace(G, m).items():
            a = np.asarray(v, np.float64).ravel()
            if "#mean" in k or "#h" in k or "#logit" in k:
                l, h = np.percentile(a, 100 - 99.99), np.percentile(a, 99.99)
                lo[k], hi[k] = min(lo.get(k, l), l), max(hi.get(k, h), h)
            else:
                amax[k] = max(amax.get(k, 0.0), float(np.percentile(np.abs(a), pct)))
    qp = {k: (max(v, 1e-8) / Q16, 0) for k, v in amax.items()}
    # every scale is snapped to float32, so C (which stores float) and NumPy quantise with the same number
    qp = {k: (float(np.float32(s_)), z) for k, (s_, z) in qp.items()}
    qp.update({k: qparams(lo[k], hi[k]) for k in lo})
    return qp


def _wscale(W, B, sx):
    a = np.abs(W.reshape(W.shape[0], -1)).max(axis=1)
    return np.maximum(np.maximum(a / 127.0, np.abs(B) / (sx * 2.0 ** 29)), 1e-12)


def build16(G: Graph, qp: dict, fixes: dict | None = None) -> list[dict]:
    fixes = fixes or {}
    prog = []
    for k, op in enumerate(G.ops):
        sx = qp[op.inputs[0]][0]
        so = qp[op.output][0]
        r = dict(kind=op.kind, inp=op.inputs, out=op.output, sx=sx, so=so, attrs=dict(op.attrs),
                 shape_in=G.shapes.get(op.inputs[0]), shape_out=G.shapes.get(op.output))
        if op.kind == "conv":
            W, B = op.w["W"], op.w["B"]
            sw = _wscale(W, B, sx)
            if k in fixes:
                W, B = fixes[k]
            r["Wq"] = np.clip(np.round(W / sw[:, None, None, None]), -127, 127).astype(np.int8)
            r["Bq"] = np.round(B / (sx * sw)).astype(np.int64)
            assert np.abs(r["Bq"]).max(initial=0) < (1 << 30), f"op {k}: repaired bias exceeds 2^30"
            assert np.abs(r["Wq"].astype(np.int64)).reshape(r["Wq"].shape[0], -1).sum(1).max() * Q16 + np.abs(r["Bq"]).max() < X_LIM, f"op {k}: accumulator bound exceeds 2^32"

            if op.attrs["act"] == "hswish":
                sp = qp[f"{op.output}#pre"][0]
                r["m"] = [quantize_multiplier(float(sx * sw[c] / sp)) for c in range(len(sw))]
                three, six = int(round(3.0 / sp)), int(round(6.0 / sp))
                maxprod = Q16 * min(Q16 + three, six)
                kk = max(0, int(np.ceil(np.log2(maxprod / 2.0 ** 30))))
                r.update(sp=sp, three=three, six=six, kshift=kk,
                         mh=quantize_multiplier(float(sp * sp * (2 ** kk) / (6.0 * so))))
            else:
                r["m"] = [quantize_multiplier(float(sx * sw[c] / so)) for c in range(len(sw))]
            r["lo"] = 0 if op.attrs["act"] == "relu" else -Q16
        elif op.kind == "se":
            n = op.output
            C, H, Wd = G.shapes[op.inputs[0]][1:]
            sm, zm = qp[f"{n}#mean"]
            sh_, zh = qp[f"{n}#h"]
            sl, zl = qp[f"{n}#logit"]

            def wq(Wm, Bv, sin):
                a = np.abs(Wm).max(axis=1)
                s = np.maximum(np.maximum(a / 127.0, np.abs(Bv) / (sin * 2.0 ** 29)), 1e-12)
                return np.clip(np.round(Wm / s[:, None]), -127, 127).astype(np.int8), s
            W1q, s1 = wq(op.w["W1"], op.w["B1"], sm)
            W2q, s2 = wq(op.w["W2"], op.w["B2"], sh_)
            r.update(
                hw=H * Wd, zm=zm, zh=zh, zl=zl,
                mmean=quantize_multiplier(float(sx / (H * Wd * sm))),
                W1q=W1q, B1q=np.round(op.w["B1"] / (sm * s1)).astype(np.int64),
                m1=[quantize_multiplier(float(sm * s1[c] / sh_)) for c in range(len(s1))],
                W2q=W2q, B2q=np.round(op.w["B2"] / (sh_ * s2)).astype(np.int64),
                m2=[quantize_multiplier(float(sh_ * s2[c] / sl)) for c in range(len(s2))],
                gate=np.round(32767.0 / (1.0 + np.exp(-deq(np.arange(QMIN, QMAX + 1), sl, zl)))).astype(np.int64),
                mo=quantize_multiplier(float(sx / (32767.0 * so))),
            )
            assert H * Wd * Q16 < X_LIM, f"op {k}: SE channel sum bound"
            assert 255 * np.abs(r["W1q"].astype(np.int64)).sum(1).max() + np.abs(r["B1q"]).max() < X_LIM
            assert 255 * np.abs(r["W2q"].astype(np.int64)).sum(1).max() + np.abs(r["B2q"]).max() < X_LIM
        elif op.kind == "add":
            sb = qp[op.inputs[1]][0]
            r.update(sb=sb, ma=quantize_multiplier(float(sx / so)), mb=quantize_multiplier(float(sb / so)))
            assert (Q16 << 15) * 2 < X_LIM  # (a << 15) and (b << 15) stay inside the requant input bound
        for key in ("m", "m1", "m2"):
            for (m0, sh) in r.get(key, []):
                assert m0 == 0 or 31 - sh >= 1, f"op {k}: multiplier needs a left shift"
        for key in ("mh", "mmean", "mo", "ma", "mb"):
            if key in r:
                assert r[key][0] == 0 or 31 - r[key][1] >= 1, f"op {k}: {key} needs a left shift"
        prog.append(r)
    return prog


def _rq(v, m, lo, hi=Q16):
    return np.clip(mbqm(v, *m), lo, hi)


def conv16(x, r):
    a = r["attrs"]
    acc = conv2d_int(x.astype(np.int64), r["Wq"].astype(np.int64), a["stride"], a["pad"], a["group"]) + r["Bq"][:, None, None]
    assert np.abs(acc).max() < X_LIM, "acc beyond the proven 2^32 bound"
    out = np.empty_like(acc)
    if a["act"] == "hswish":
        for c in range(acc.shape[0]):
            p = _rq(acc[c], r["m"][c], -Q16)
            t = np.clip(p + r["three"], 0, r["six"])
            prod = rdbpot(p * t, r["kshift"])
            out[c] = _rq(prod, r["mh"], -Q16)
    else:
        for c in range(acc.shape[0]):
            out[c] = _rq(acc[c], r["m"][c], r["lo"])
    return out.astype(np.int16)


def se16(x, r):
    C = x.shape[0]
    xs = x.astype(np.int64)
    ssum = xs.reshape(C, -1).sum(axis=1)
    qm = np.clip(mbqm(ssum, *r["mmean"]) + r["zm"], QMIN, QMAX)
    a1 = r["W1q"].astype(np.int64) @ (qm - r["zm"]) + r["B1q"]
    h = np.array([mbqm(np.array([a1[i]]), *r["m1"][i])[0] for i in range(len(a1))]) + r["zh"]
    h = np.clip(h, r["zh"], QMAX)
    a2 = r["W2q"].astype(np.int64) @ (h - r["zh"]) + r["B2q"]
    lg = np.array([mbqm(np.array([a2[i]]), *r["m2"][i])[0] for i in range(len(a2))]) + r["zl"]
    lg = np.clip(lg, QMIN, QMAX)
    g = r["gate"][lg - QMIN]
    return np.clip(mbqm(xs * g[:, None, None], *r["mo"]), -Q16, Q16).astype(np.int16)


def add16(a, b, r):
    ta = mbqm(a.astype(np.int64) << 15, *r["ma"])
    tb = mbqm(b.astype(np.int64) << 15, *r["mb"])
    return np.clip(rdbpot(ta + tb, 15), -Q16, Q16).astype(np.int16)


def run16(prog, x16, input_name, keep=False):
    env = {input_name: x16}
    for r in prog:
        x = env[r["inp"][0]]
        if r["kind"] == "conv":
            y = conv16(x, r)
        elif r["kind"] == "se":
            y = se16(x, r)
        elif r["kind"] == "add":
            y = add16(x, env[r["inp"][1]], r)
        else:
            C = x.shape[0]
            s = x.astype(np.int64).reshape(C, -1).sum(axis=1)
            v = s / x[0].size * r["sx"]
            y = (v / max(np.linalg.norm(v), 1e-12)).astype(np.float32)
        env[r["out"]] = y
    out = env[prog[-1]["out"]]
    return (out, env) if keep else out
