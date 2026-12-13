"""Nzeve's scorer, Python reference (mirrored by nzeve/score.c).

Score = max(kNN score, residual score):
  kNN       Injini's KnnScorer (k=2, cosine) on whitened 128-d embeddings, standardised leave-one-out.
  residual  energy of the embedding outside the whitener's 128-d PCA subspace, standardised by the mean and the
            population sd over the enrolled clips.
The kNN alone misses gross new faults (a whine, knocks, a dead microphone): PCA to 128 dims drops the directions
healthy machines do not use, which is where those land. The residual measures exactly that dropped part.
"""
import sys

import numpy as np


def _injini():
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "injini"))
    from anomaly import KnnScorer  # noqa: E402
    return KnnScorer


class Residual:
    def __init__(self, mean, W):
        self.mean = mean
        self.V = W / np.linalg.norm(W, axis=0, keepdims=True)   # whitening columns -> orthonormal PCA basis

    def energy(self, E):
        X = (E - self.mean) / (np.linalg.norm(E, axis=-1, keepdims=True) + 1e-12)   # as score.c: finite for a zero embedding, never NaN
        return (X ** 2).sum(-1) - ((X @ self.V) ** 2).sum(-1)

    def fit(self, E):
        r = self.energy(E)
        self.m, self.s = r.mean(), r.std() + 1e-12
        return self

    def score(self, E):
        return (self.energy(E) - self.m) / self.s


class Combined:
    """fit(enrolled embeddings), score(embeddings) -> max(kNN z, residual z)."""
    def __init__(self, whitener):
        self.wh = whitener
        self.knn = _injini()(k=2)
        self.res = Residual(whitener.mean_, whitener.W_)

    def fit(self, E):
        self.knn.fit(self.wh.transform(E))
        self.res.fit(E)
        return self

    def score(self, E):
        return np.maximum(self.knn.score(self.wh.transform(E)), self.res.score(E))
