"""Nonlinear readouts: ReLU and leaky ReLU, as a fixed random layer or a trained one (plain numpy).

A ReLU unit is a hinge: max(0, w . x + b) is zero on one side of the plane w . x + b = 0 and grows linearly on the
other. A weighted sum of enough hinges bends a linear map into any continuous one. Two ways to use them:

  RandomFeatures   the hinges are drawn at random and fixed; only how much of each to use is fitted, by least squares.
                   The nonlinearity is fixed and the learning stays linear, as in a reservoir.
  MLP              one hidden layer of hinges, all of it trained by gradient descent (Adam) on the mean square error.
                   A unit whose input is negative for every row gets no gradient and stops learning: a dead ReLU.
                   Leaky ReLU, max(a x, x) with a small slope a, always lets some gradient through.

Inputs are standardized on the training rows, so the random hinges fall across the data whatever its scale.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def activation(z: np.ndarray, kind: str, slope: float = 0.01) -> np.ndarray:
    if kind == "relu":
        return np.maximum(z, 0.0)
    if kind == "leaky":
        return np.where(z > 0, z, slope * z)
    raise ValueError(kind)


def activation_grad(z: np.ndarray, kind: str, slope: float = 0.01) -> np.ndarray:
    if kind == "relu":
        return (z > 0).astype(z.dtype)
    if kind == "leaky":
        return np.where(z > 0, 1.0, slope)
    raise ValueError(kind)


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @staticmethod
    def fit(X: np.ndarray) -> "Standardizer":
        s = X.std(0)
        return Standardizer(X.mean(0), np.where(s > 0, s, 1.0))

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.std


def _lstsq(A, B):
    return np.linalg.lstsq(A, B, rcond=None)[0]


@dataclass
class RandomFeatures:
    """Readout on [x, act(W x~ + b), 1]: W ~ N(0, 1/d) and b ~ N(0, 1) fixed, the output weights by least squares."""
    units: int
    kind: str = "relu"
    slope: float = 0.01
    seed: int = 0
    scaler: Standardizer | None = None
    W: np.ndarray | None = None
    b: np.ndarray | None = None
    out: np.ndarray | None = None

    def _pre(self, X: np.ndarray) -> np.ndarray:
        return self.scaler(X) @ self.W + self.b

    def design(self, X: np.ndarray) -> np.ndarray:
        H = activation(self._pre(X), self.kind, self.slope)
        return np.hstack([X, H, np.ones((len(X), 1))])

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "RandomFeatures":
        rng = np.random.default_rng(self.seed)
        d = X.shape[1]
        self.scaler = Standardizer.fit(X)
        self.W = rng.normal(0.0, 1.0 / np.sqrt(d), (d, self.units))
        self.b = rng.normal(0.0, 1.0, self.units)
        self.out = _lstsq(self.design(X), Y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.design(X) @ self.out

    def never_active(self, X: np.ndarray) -> float:
        """Share of units whose input is negative on every row: dead for ReLU, only leaking for leaky ReLU."""
        return float((self._pre(X) <= 0).all(0).mean())

    @property
    def learned(self) -> int:
        return int(self.out.size)


@dataclass
class MLP:
    """One hidden layer, trained by Adam on the mean square error, with early stopping on held-out rows."""
    units: int = 128
    kind: str = "relu"
    slope: float = 0.01
    lr: float = 1e-3
    batch: int = 1024
    epochs: int = 40
    patience: int = 5
    seed: int = 0
    scaler: Standardizer | None = None
    yscale: np.ndarray | None = None
    params: dict = field(default_factory=dict)
    history: list = field(default_factory=list)

    def init(self, d: int, k: int, rng) -> None:
        self.params = {"W1": rng.normal(0.0, np.sqrt(2.0 / d), (d, self.units)), "b1": np.zeros(self.units),
                       "W2": rng.normal(0.0, np.sqrt(1.0 / self.units), (self.units, k)) * 0.1, "b2": np.zeros(k)}

    def _forward(self, Xs):
        p = self.params
        Z = Xs @ p["W1"] + p["b1"]
        A = activation(Z, self.kind, self.slope)
        return Z, A, A @ p["W2"] + p["b2"]

    def loss_and_grads(self, Xs: np.ndarray, Ys: np.ndarray):
        """Mean square error over every entry, and its gradient with respect to every parameter."""
        p = self.params
        Z, A, out = self._forward(Xs)
        R = out - Ys
        n = R.size
        dout = 2.0 * R / n
        g = {"W2": A.T @ dout, "b2": dout.sum(0)}
        dZ = (dout @ p["W2"].T) * activation_grad(Z, self.kind, self.slope)
        g["W1"] = Xs.T @ dZ
        g["b1"] = dZ.sum(0)
        return float((R**2).mean()), g

    def fit(self, X: np.ndarray, Y: np.ndarray, Xval: np.ndarray, Yval: np.ndarray) -> "MLP":
        rng = np.random.default_rng(self.seed)
        self.scaler = Standardizer.fit(X)
        self.yscale = np.where(Y.std(0) > 0, Y.std(0), 1.0)
        Xs, Ys = self.scaler(X), Y / self.yscale
        Xv, Yv = self.scaler(Xval), Yval / self.yscale
        self.init(X.shape[1], Y.shape[1], rng)
        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v2 = {k: np.zeros_like(v) for k, v in self.params.items()}
        b1, b2, eps, t = 0.9, 0.999, 1e-8, 0
        best, best_params, wait = np.inf, None, 0
        for epoch in range(self.epochs):
            order = rng.permutation(len(Xs))
            for i in range(0, len(Xs), self.batch):
                idx = order[i:i + self.batch]
                _, g = self.loss_and_grads(Xs[idx], Ys[idx])
                t += 1
                for k in self.params:
                    m[k] = b1 * m[k] + (1 - b1) * g[k]
                    v2[k] = b2 * v2[k] + (1 - b2) * g[k] ** 2
                    self.params[k] -= self.lr * (m[k] / (1 - b1**t)) / (np.sqrt(v2[k] / (1 - b2**t)) + eps)
            val = float(((self._forward(Xv)[2] - Yv) ** 2).mean())
            self.history.append(val)
            if val < best - 1e-9:
                best, best_params, wait = val, {k: v.copy() for k, v in self.params.items()}, 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.params = best_params
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._forward(self.scaler(X))[2] * self.yscale

    def never_active(self, X: np.ndarray) -> float:
        """Share of hidden units whose input is negative on every row (dead, for ReLU)."""
        return float((self._forward(self.scaler(X))[0] <= 0).all(0).mean())

    @property
    def learned(self) -> int:
        return int(sum(v.size for v in self.params.values()))
