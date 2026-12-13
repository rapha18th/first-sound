"""nzc quantiser and integer golden model.

Scheme (integer-only from the int8 input to the last int8 feature map):
  activations  int8 asymmetric, per tensor (scale s, zero point z), calibrated on real log-mels
  weights      int8 symmetric, per output channel
  bias         int32 at scale s_x * s_w[c]
  requant      TFLite-style fixed point: M = M0 * 2^shift, M0 in [2^30, 2^31),
               SaturatingRoundingDoublingHighMul then RoundingDivideByPOT
  hswish       conv -> int8 pre-activation (own scale) -> 256-entry LUT -> int8
  sigmoid      SE gate: int8 logit -> 256-entry LUT -> Q15 gate
  add          both inputs rescaled at 2^20 headroom, summed, shifted back

Every op here is mirrored line for line in nzeve/nzrt.c. The golden model and the C must agree bit for bit.
"""
from __future__ import annotations

import numpy as np

from ir import Graph, conv2d, hswish

QMIN, QMAX = -128, 127


# ---------------------------------------------------------------- fixed-point primitives (int64 numpy)


def quantize_multiplier(real: float) -> tuple[int, int]:
    if real == 0.0:
        return 0, 0
    m, e = np.frexp(real)  # real = m * 2^e, m in [0.5, 1)
    q = int(round(m * (1 << 31)))
    if q == (1 << 31):
        q //= 2
        e += 1
    return q, int(e)


def srdhm(a: np.ndarray, b: int) -> np.ndarray:
    """SaturatingRoundingDoublingHighMul(int32 a, int32 b) -> int32, vectorised."""
    a = a.astype(np.int64)
    ab = a * np.int64(b)
    nudge = np.where(ab >= 0, np.int64(1 << 30), np.int64(1 - (1 << 30)))
    num = ab + nudge
    # C semantics: integer division truncating toward zero.
    res = np.where(num >= 0, num >> 31, -((-num) >> 31))
    sat = (a == -(1 << 31)) & (b == -(1 << 31))
    return np.where(sat, (1 << 31) - 1, res)


def rdbpot(x: np.ndarray, exponent: int) -> np.ndarray:
    """RoundingDivideByPOT."""
    if exponent <= 0:
        return x
    x = x.astype(np.int64)
    mask = np.int64((1 << exponent) - 1)
    remainder = x & mask
    threshold = (mask >> 1) + np.where(x < 0, 1, 0)
    return (x >> exponent) + np.where(remainder > threshold, 1, 0)


def mbqm(x: np.ndarray, m0: int, shift: int) -> np.ndarray:
    """MultiplyByQuantizedMultiplier."""
    left = shift if shift > 0 else 0
    right = -shift if shift < 0 else 0
    a = x.astype(np.int64) * (1 << left)
    assert np.abs(a).max(initial=0) < (1 << 31), "requant input overflows int32"
    return rdbpot(srdhm(a, m0), right)


def qparams(lo: float, hi: float) -> tuple[float, int]:
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    s = (hi - lo) / 255.0 or 1e-8
    z = int(round(QMIN - lo / s))
    return float(s), int(np.clip(z, QMIN, QMAX))


def quant(x: np.ndarray, s: float, z: int) -> np.ndarray:
    # round half away from zero, matching C lroundf
    v = x.astype(np.float64) / s
    r = np.sign(v) * np.floor(np.abs(v) + 0.5)
    return np.clip(r + z, QMIN, QMAX).astype(np.int8)


def deq(q, s, z):
    return (q.astype(np.float64) - z) * s


# ---------------------------------------------------------------- calibration


def fp32_trace(G: Graph, logmel: np.ndarray) -> dict:
    """Run fp32 and record every tensor the integer model quantises, including hidden ones."""
    rec = {G.input: logmel[None].astype(np.float32)}
    env = dict(rec)
    for k, op in enumerate(G.ops):
        x = env[op.inputs[0]]
        if op.kind == "conv":
            y = conv2d(x, op.w["W"], op.w["B"], op.attrs["stride"], op.attrs["pad"], op.attrs["group"])
            if op.attrs["act"] == "hswish":
                rec[f"{op.output}#pre"] = y
                y = hswish(y)
            elif op.attrs["act"] == "relu":
                y = np.maximum(y, 0)
        elif op.kind == "se":
            s = x.mean(axis=(1, 2), dtype=np.float64)
            rec[f"{op.output}#mean"] = s
            h = np.maximum(op.w["W1"] @ s + op.w["B1"], 0)
            rec[f"{op.output}#h"] = h
            zl = op.w["W2"] @ h + op.w["B2"]
            rec[f"{op.output}#logit"] = zl
            y = x * (1.0 / (1.0 + np.exp(-zl)))[:, None, None]
        elif op.kind == "add":
            y = x.astype(np.float64) + env[op.inputs[1]]
        elif op.kind == "gap_l2":
            v = x.mean(axis=(1, 2), dtype=np.float64)
            y = v / max(np.linalg.norm(v), 1e-12)
        env[op.output] = y.astype(np.float32)
        rec[op.output] = env[op.output]
    return rec


def calibrate(G: Graph, mels, pct: float = 99.99) -> dict:
    """Per-tensor ranges from percentiles of real activations. Returns {name: (s, z)}."""
    lo, hi = {}, {}
    for m in mels:
        for k, v in fp32_trace(G, m).items():
            a = np.asarray(v, np.float64).ravel()
            l, h = np.percentile(a, 100 - pct), np.percentile(a, pct)
            lo[k] = min(lo.get(k, l), l)
            hi[k] = max(hi.get(k, h), h)
    return {k: qparams(lo[k], hi[k]) for k in lo}


# ---------------------------------------------------------------- compile to integer program


def build_qprog(G: Graph, qp: dict, fixes: dict | None = None) -> list[dict]:
    """Turn the fp32 IR plus calibration into a list of fully integer op records."""
    prog = []
    fixes = fixes or {}
    for k_op, op in enumerate(G.ops):
        sx, zx = qp[op.inputs[0]]
        so, zo = qp[op.output]
        rec = dict(kind=op.kind, inp=op.inputs, out=op.output, sx=sx, zx=zx, so=so, zo=zo, attrs=dict(op.attrs))
        if op.kind == "conv":
            W, B = op.w["W"], op.w["B"]
            amax = np.abs(W.reshape(W.shape[0], -1)).max(axis=1)
            # Floor the scale so the int32 bias keeps 2 bits of headroom: bias-dominated channels stay exact.
            sw = np.maximum(np.maximum(amax / 127.0, np.abs(B) / (sx * 2.0 ** 29)), 1e-12)
            if k_op in fixes:  # adaptive rounding + bias correction (nzc/wfix.py), same scales
                W, B = fixes[k_op]
            Wq = np.clip(np.round(W / sw[:, None, None, None]), -127, 127).astype(np.int8)
            Bq = np.round(B / (sx * sw)).astype(np.int64)
            act = op.attrs["act"]
            if act == "hswish":
                sp, zp = qp[f"{op.output}#pre"]
                tgt_s, tgt_z = sp, zp
                # LUT: int8 pre-activation -> int8 output
                qin = np.arange(QMIN, QMAX + 1)
                lut = quant(hswish(deq(qin, sp, zp)), so, zo)
                rec.update(sp=sp, zp=zp, lut=lut)
            else:
                tgt_s, tgt_z = so, zo
            mult = [quantize_multiplier(float(sx * sw[c] / tgt_s)) for c in range(len(sw))]
            rec.update(Wq=Wq, Bq=Bq, m0=np.array([m for m, _ in mult], np.int64),
                       sh=np.array([s for _, s in mult], np.int64), tz=tgt_z,
                       lo=(zo if act == "relu" else QMIN))
        elif op.kind == "se":
            n = op.output
            sm, zm = qp[f"{n}#mean"]
            sh_, zh = qp[f"{n}#h"]
            sl, zl = qp[f"{n}#logit"]
            W1, B1, W2, B2 = op.w["W1"], op.w["B1"], op.w["W2"], op.w["B2"]
            hw = None  # filled at run time from the input shape
            def wq(W, B, sin):
                a = np.abs(W).max(axis=1)
                s = np.maximum(np.maximum(a / 127.0, np.abs(B) / (sin * 2.0 ** 29)), 1e-12)
                return np.clip(np.round(W / s[:, None]), -127, 127).astype(np.int8), s
            W1q, s1 = wq(W1, B1, sm)
            W2q, s2 = wq(W2, B2, sh_)
            rec.update(
                sm=sm, zm=zm, sh_=sh_, zh=zh, sl=sl, zl=zl,
                W1q=W1q, B1q=np.round(B1 / (sm * s1)).astype(np.int64),
                m1=[quantize_multiplier(float(sm * s1[c] / sh_)) for c in range(len(s1))],
                W2q=W2q, B2q=np.round(B2 / (sh_ * s2)).astype(np.int64),
                m2=[quantize_multiplier(float(sh_ * s2[c] / sl)) for c in range(len(s2))],
                gate=np.round(32767.0 / (1.0 + np.exp(-deq(np.arange(QMIN, QMAX + 1), sl, zl)))).astype(np.int64),
                mo=quantize_multiplier(float(sx / (32767.0 * so))),
            )
        elif op.kind == "add":
            sb, zb = qp[op.inputs[1]]
            rec.update(sb=sb, zb=zb, ma=quantize_multiplier(float(sx / so)), mb=quantize_multiplier(float(sb / so)))
        prog.append(rec)
    return prog


# ---------------------------------------------------------------- integer golden executor


def _conv_int(x8, r):
    """x8 int8 (C,H,W). Returns int8 output. Accumulates exactly in int64 (fits int32 by construction)."""
    a = r["attrs"]
    W = r["Wq"].astype(np.int64)
    xc = x8.astype(np.int64) - r["zx"]
    acc = conv2d_int(xc, W, a["stride"], a["pad"], a["group"]) + r["Bq"][:, None, None]
    assert np.abs(acc).max() < (1 << 31)
    out = np.empty_like(acc)
    for c in range(acc.shape[0]):
        out[c] = mbqm(acc[c], int(r["m0"][c]), int(r["sh"][c]))
    out = np.clip(out + r["tz"], r["lo"], QMAX)
    if a["act"] == "hswish":
        out = r["lut"][out - QMIN]
    return out.astype(np.int8)


def conv2d_int(xc, W, stride, pad, group):
    """Exact integer convolution. xc already zero-point corrected; padding value is 0 (== zero point)."""
    C, H, Wd = xc.shape
    O, Cg, K, _ = W.shape
    xp = np.pad(xc, ((0, 0), (pad, pad), (pad, pad)))
    Ho = (H + 2 * pad - K) // stride + 1
    Wo = (Wd + 2 * pad - K) // stride + 1
    out = np.empty((O, Ho, Wo), np.int64)
    og = O // group
    for gi in range(group):
        xs = xp[gi * Cg:(gi + 1) * Cg]
        cols = np.empty((Cg * K * K, Ho * Wo), np.int64)
        r = 0
        for c in range(Cg):
            for i in range(K):
                for j in range(K):
                    cols[r] = xs[c, i:i + stride * Ho:stride, j:j + stride * Wo:stride].ravel()
                    r += 1
        out[gi * og:(gi + 1) * og] = (W[gi * og:(gi + 1) * og].reshape(og, -1) @ cols).reshape(og, Ho, Wo)
    return out


def _se_int(x8, r):
    C, H, W = x8.shape
    n = H * W
    xs = x8.astype(np.int64)
    ssum = xs.reshape(C, -1).sum(axis=1) - n * r["zx"]
    m0, sh = quantize_multiplier(float(r["sx"] / (n * r["sm"])))
    qm = np.clip(mbqm(ssum, m0, sh) + r["zm"], QMIN, QMAX)
    a1 = r["W1q"].astype(np.int64) @ (qm - r["zm"]) + r["B1q"]
    h = np.array([mbqm(np.array([a1[c]]), *r["m1"][c])[0] for c in range(len(a1))]) + r["zh"]
    h = np.clip(h, r["zh"], QMAX)  # relu
    a2 = r["W2q"].astype(np.int64) @ (h - r["zh"]) + r["B2q"]
    lg = np.array([mbqm(np.array([a2[c]]), *r["m2"][c])[0] for c in range(len(a2))]) + r["zl"]
    lg = np.clip(lg, QMIN, QMAX)
    g = r["gate"][lg - QMIN]  # Q15, per channel
    prod = (xs - r["zx"]) * g[:, None, None]
    out = np.clip(mbqm(prod, *r["mo"]) + r["zo"], QMIN, QMAX)
    return out.astype(np.int8), (qm, h, lg)


def _add_int(a8, b8, r):
    ta = mbqm((a8.astype(np.int64) - r["zx"]) << 20, *r["ma"])
    tb = mbqm((b8.astype(np.int64) - r["zb"]) << 20, *r["mb"])
    return np.clip(rdbpot(ta + tb, 20) + r["zo"], QMIN, QMAX).astype(np.int8)


def run_int(prog, x8: np.ndarray, input_name: str, keep: bool = False):
    """x8: int8 (1,128,T) quantised log-mel. Returns float embedding (384,) and int tensors if keep."""
    env = {input_name: x8}
    for r in prog:
        x = env[r["inp"][0]]
        if r["kind"] == "conv":
            y = _conv_int(x, r)
        elif r["kind"] == "se":
            y, _ = _se_int(x, r)
        elif r["kind"] == "add":
            y = _add_int(x, env[r["inp"][1]], r)
        elif r["kind"] == "gap_l2":
            C = x.shape[0]
            s = x.astype(np.int64).reshape(C, -1).sum(axis=1)
            v = (s / x[0].size - r["zx"]) * r["sx"]
            y = (v / max(np.linalg.norm(v), 1e-12)).astype(np.float32)
        env[r["out"]] = y
    emb = env[prog[-1]["out"]]
    return (emb, env) if keep else emb
