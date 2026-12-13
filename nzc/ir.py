"""nzc IR: lower a folded ONNX graph of the EfficientAT MobileNetV3 into a short list of fused ops.

Every tensor is NCHW with N=1, so Squeeze, Unsqueeze, Reshape, Flatten, single-input Concat,
ReduceMax over a singleton axis and Expand are views. They become aliases and cost nothing.

Fused ops produced:
  conv      Conv + optional activation (none, relu, hswish). Grouped and depthwise included.
  se        ReduceMean(H,W) -> Gemm -> Relu -> Gemm -> Sigmoid -> channel scale of its input.
  add       Elementwise residual add.
  gap_l2    GlobalAveragePool -> Flatten -> L2 normalise (the embedding head).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference

VIEW_OPS = {"Squeeze", "Unsqueeze", "Reshape", "Flatten", "Expand"}


@dataclass
class Op:
    kind: str
    inputs: list[str]
    output: str
    attrs: dict = field(default_factory=dict)
    w: dict = field(default_factory=dict)


@dataclass
class Graph:
    ops: list[Op]
    shapes: dict[str, tuple]
    input: str
    output: str


def _attrs(n):
    return {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}


def lower(path: str) -> Graph:
    m = shape_inference.infer_shapes(onnx.load(path))
    g = m.graph
    init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    shapes = {}
    for v in list(g.value_info) + list(g.input) + list(g.output):
        shapes[v.name] = tuple(d.dim_value for d in v.type.tensor_type.shape.dim)

    alias: dict[str, str] = {}

    def R(x):
        while x in alias:
            x = alias[x]
        return x

    producers = {}
    consumers: dict[str, list] = {}
    for n in g.node:
        for o in n.output:
            producers[o] = n
        for i in n.input:
            consumers.setdefault(i, []).append(n)

    ops: list[Op] = []
    done: set[int] = set()
    nodes = list(g.node)
    idx = {id(n): k for k, n in enumerate(nodes)}

    def only_consumer(t):
        c = consumers.get(t, [])
        return c[0] if len(c) == 1 else None

    for k, n in enumerate(nodes):
        if id(n) in done:
            continue
        t = n.op_type
        if t in VIEW_OPS or (t == "Concat" and len(n.input) == 1):
            alias[n.output[0]] = n.input[0]
            continue
        if t == "ReduceMax" and _attrs(n).get("axes") == [0]:
            alias[n.output[0]] = n.input[0]  # max over a singleton stack
            continue
        if t == "Conv":
            a = _attrs(n)
            W = init[n.input[1]].astype(np.float32)
            B = init[n.input[2]].astype(np.float32) if len(n.input) > 2 else np.zeros(W.shape[0], np.float32)
            act, out = "none", n.output[0]
            c = consumers.get(out, [])
            if len(c) == 1 and c[0].op_type == "Relu":
                act, out = "relu", c[0].output[0]
                done.add(id(c[0]))
            elif len(c) == 2 and {x.op_type for x in c} == {"HardSigmoid", "Mul"}:
                hs = [x for x in c if x.op_type == "HardSigmoid"][0]
                mul = [x for x in c if x.op_type == "Mul"][0]
                if hs.output[0] in mul.input:
                    act, out = "hswish", mul.output[0]
                    done.update({id(hs), id(mul)})
            ops.append(Op("conv", [n.input[0]], out, dict(
                stride=a["strides"][0], pad=a["pads"][0], k=a["kernel_shape"][0], group=a["group"], act=act),
                {"W": W, "B": B}))
            continue
        if t == "ReduceMean" and _attrs(n).get("axes") == [2, 3]:
            # Walk the SE chain: Squeeze* -> Gemm -> Relu -> Gemm -> Sigmoid -> Reshape -> Mul(x).
            chain, cur = [], n
            while True:
                nxt = only_consumer(cur.output[0])
                if nxt is None:
                    break
                chain.append(nxt)
                cur = nxt
                if nxt.op_type == "Mul":
                    break
            kinds = [c.op_type for c in chain if c.op_type not in VIEW_OPS]
            assert kinds == ["Gemm", "Relu", "Gemm", "Sigmoid", "Mul"], kinds
            gemms = [c for c in chain if c.op_type == "Gemm"]
            mul = chain[-1]
            x = n.input[0]
            for c in chain:
                done.add(id(c))
            ops.append(Op("se", [x], mul.output[0], {}, {
                "W1": init[gemms[0].input[1]].astype(np.float32), "B1": init[gemms[0].input[2]].astype(np.float32),
                "W2": init[gemms[1].input[1]].astype(np.float32), "B2": init[gemms[1].input[2]].astype(np.float32)}))
            continue
        if t == "Add":
            ops.append(Op("add", list(n.input), n.output[0]))
            continue
        if t == "GlobalAveragePool":
            # GAP -> Flatten -> ReduceL2 -> Clip -> Expand -> Div : the normalised embedding.
            tail = [x for x in nodes[k + 1:]]
            for x in tail:
                done.add(id(x))
            ops.append(Op("gap_l2", [n.input[0]], g.output[0].name))
            continue
        raise NotImplementedError(f"op {t} at node {k}")

    for op in ops:
        op.inputs = [R(i) for i in op.inputs]
    return Graph(ops, shapes, g.input[0].name, g.output[0].name)


# ----------------------------------------------------------------------------- fp32 reference


def hswish(x):
    return x * np.clip(x / 6.0 + 0.5, 0.0, 1.0)


def conv2d(x, W, B, stride, pad, group):
    """x (C,H,W) float32. Direct grouped convolution in float64 accumulators."""
    C, H, Wd = x.shape
    O, Cg, K, _ = W.shape
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    Ho = (H + 2 * pad - K) // stride + 1
    Wo = (Wd + 2 * pad - K) // stride + 1
    out = np.empty((O, Ho, Wo), np.float64)
    og = O // group
    for gi in range(group):
        xs = xp[gi * Cg:(gi + 1) * Cg]
        # im2col for this group
        cols = np.empty((Cg * K * K, Ho * Wo), np.float64)
        r = 0
        for c in range(Cg):
            for i in range(K):
                for j in range(K):
                    cols[r] = xs[c, i:i + stride * Ho:stride, j:j + stride * Wo:stride].ravel()
                    r += 1
        Wg = W[gi * og:(gi + 1) * og].reshape(og, -1).astype(np.float64)
        out[gi * og:(gi + 1) * og] = (Wg @ cols).reshape(og, Ho, Wo)
    return out + B.astype(np.float64)[:, None, None]


def run_fp32(G: Graph, logmel: np.ndarray, keep: bool = False):
    """logmel (128, T). Returns embedding (384,), and every tensor if keep."""
    env = {G.input: logmel[None].astype(np.float32)}
    for op in G.ops:
        x = env[op.inputs[0]]
        if op.kind == "conv":
            y = conv2d(x, op.w["W"], op.w["B"], op.attrs["stride"], op.attrs["pad"], op.attrs["group"])
            if op.attrs["act"] == "relu":
                y = np.maximum(y, 0)
            elif op.attrs["act"] == "hswish":
                y = hswish(y)
        elif op.kind == "se":
            s = x.mean(axis=(1, 2), dtype=np.float64)
            h = np.maximum(op.w["W1"] @ s + op.w["B1"], 0)
            z = op.w["W2"] @ h + op.w["B2"]
            y = x * (1.0 / (1.0 + np.exp(-z)))[:, None, None]
        elif op.kind == "add":
            y = x.astype(np.float64) + env[op.inputs[1]]
        elif op.kind == "gap_l2":
            v = x.mean(axis=(1, 2), dtype=np.float64)
            y = v / max(np.linalg.norm(v), 1e-12)
        env[op.output] = y.astype(np.float32)
    out = env[G.output]
    return (out, env) if keep else out
