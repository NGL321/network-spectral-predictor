"""Subspace identification (Part 3, S6): the classical answer to "learn a linear system you cannot see inside".

Canonical variate analysis (Larimore 1990; Van Overschee and De Moor 1996, ch. 3): from the readings alone, the
directions in which the recent past best predicts the near future are the system's states, as many as the past and
future share. With a stacked past window p(t) = [y(t-1); ...; y(t-P)] and future window f(t) = [y(t); ...; y(t+F-1)],

    Sigma_ff^(-1/2) Sigma_fp Sigma_pp^(-1/2) = U diag(s) V^T,

the singular values s are the canonical correlations between past and future: one near 1 per state the readings
reveal, the rest at the level noise and finite data leave. The first n canonical variates of the past,
x(t) = V_n^T Sigma_pp^(-1/2) p(t), are a state sequence of an order-n model, whose matrices then follow by least
squares in innovation form:

    y(t) = C x(t) + e(t),        x(t+1) = A x(t) + K e(t).

The one-step predictor is the model's steady Kalman filter, x(t+1|t) = A x(t|t-1) + K (y(t) - C x(t|t-1)). A black
box: its states are whatever linear mixtures of bodies and rates the data choose, so it says how many states there are,
and predicts, but not which body is where.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SubspaceModel:
    A: np.ndarray        # (n, n)
    C: np.ndarray        # (m, n)
    K: np.ndarray        # (n, m) the steady Kalman gain, innovation form
    mean: np.ndarray     # (m,) the readings' mean, taken off before fitting
    correlations: np.ndarray    # every canonical correlation between past and future, largest first


def _inv_sqrt(S: np.ndarray, rel: float = 1e-10) -> np.ndarray:
    w, V = np.linalg.eigh(0.5 * (S + S.T))
    w = np.maximum(w, rel * w.max())
    return V @ np.diag(w ** -0.5) @ V.T


def windows(Y: np.ndarray, past: int, future: int):
    """Stacked past and future windows of every run, (rows, past m) and (rows, future m). Y (runs, T, m)."""
    T = Y.shape[1]
    P = np.stack([Y[:, past - 1 - j:T - future - j] for j in range(past)], 2)        # y(t-1), y(t-2), ...
    F = np.stack([Y[:, past + j:T - future + 1 + j] for j in range(future)], 2)       # y(t), y(t+1), ...
    m = Y.shape[2]
    return P.reshape(-1, past * m), F.reshape(-1, future * m)


def correlations(Y: np.ndarray, past: int, future: int) -> np.ndarray:
    """The canonical correlations between past and future windows, largest first."""
    P, F = windows(Y - Y.mean(axis=(0, 1)), past, future)
    Spp, Sff, Sfp = P.T @ P / len(P), F.T @ F / len(F), F.T @ P / len(P)
    return np.linalg.svd(_inv_sqrt(Sff) @ Sfp @ _inv_sqrt(Spp), compute_uv=False)


def order_from(corr: np.ndarray, threshold: float) -> int:
    """The number of canonical correlations above `threshold`: the states the readings reveal."""
    return int((np.asarray(corr) > threshold).sum())


def cva(Y: np.ndarray, past: int, future: int, order: int) -> SubspaceModel:
    """An order-`order` model of the readings Y (runs, T, m) by canonical variate analysis."""
    mean = Y.mean(axis=(0, 1))
    Yc = Y - mean
    runs, _, m = Y.shape
    P, F = windows(Yc, past, future)
    Spp, Sff, Sfp = P.T @ P / len(P), F.T @ F / len(F), F.T @ P / len(P)
    Wp = _inv_sqrt(Spp)
    _, s, Vt = np.linalg.svd(_inv_sqrt(Sff) @ Sfp @ Wp)
    X = (P @ Wp @ Vt[:order].T).reshape(runs, -1, order)                  # x(t), t = past .. past + rows - 1
    Yt = Yc[:, past:past + X.shape[1]]                                      # y(t) at the same ticks
    C = np.linalg.lstsq(X.reshape(-1, order), Yt.reshape(-1, m), rcond=None)[0].T
    E = Yt - X @ C.T
    Z = np.concatenate([X[:, :-1], E[:, :-1]], 2).reshape(-1, order + m)
    AK = np.linalg.lstsq(Z, X[:, 1:].reshape(-1, order), rcond=None)[0].T
    return SubspaceModel(AK[:, :order], C, AK[:, order:], mean, s)


def predict(model: SubspaceModel, Y: np.ndarray) -> np.ndarray:
    """One-step predictions from the model's steady filter, started at zero: index t predicts y(t + 1).
    Y (runs, T, m) -> (runs, T, m)."""
    runs, T, m = Y.shape
    x = np.zeros((runs, len(model.A)))
    out = np.empty((runs, T, m))
    Yc = Y - model.mean
    for t in range(T):
        x = x @ model.A.T + (Yc[:, t] - x @ model.C.T) @ model.K.T      # x(t+1|t)
        out[:, t] = x @ model.C.T + model.mean
    return out
