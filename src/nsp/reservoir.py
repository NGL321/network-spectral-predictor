"""Reservoirs as tanks (the R series): one fixed, identical bank of memory traces per body, graph only in the readout.

The picture: every body has its own sealed tank, and all tanks are alike. A body's measurements push the water in its
tank; nothing crosses between tanks. Observers (the readouts, the only learned part) call out each body's next
measurement from what they see: their own tank directly, and each neighbour's tank through a lens (the sheaf's
restriction maps). So the graph lives only in the readout.

A tank is a bank of modes. Mode k keeps a fading trace of the body's past measurements,

    z_k(t) = mu_k z_k(t-1) + (1 - |mu_k|) y(t-1),        features at t: y(t), then Re z_k(t) (and Im z_k(t))

with mu_k = exp(-1/tau_k) for a diffusive tank (real decays; timescales tau_k = 1, 2, 4, ... ticks, an octave ladder)
and mu_k = exp(-1/tau_k + i w_k) for a wave-like tank (damped ringing at w_k radians per tick). The factor
(1 - |mu_k|) keeps every trace on the scale of y. The same tank runs on each tilt component of each body.

Frames. Each body's measurements are rotated into a standard frame before they reach its tank: the principal axes of
its springs, S_v = sum over its springs of n_e n_e^T. The lenses carry a neighbour's frame into the body's own: the
sheaf Laplacian written in body frames, R^T L_F R with R = blockdiag(R_v).

Readouts, fitted by least squares on the one-step error:
  shared   one set of scalar weights for every body, on its own features and on the sheaf Laplacian of the features
           (reach 1; reach 2 adds its square). Scalars times vectors, so rotation-equivariant by construction.
  local    each body its own full weights on its own and its neighbours' features.
  all      each body its own full weights on every tank: the tanks read as one pool of the same capacity.
References:
  dense    one random linear reservoir of the same total size, driven by every body: the unconstrained pool.
  physics  q(t+1) = a q(t) + b q(t-1) + c (L_F q)(t): three numbers, one step of memory, no filtering.
  kalman   the oracle Kalman filter (true model, true noise). The exact one (`kalman_exact`) starts from the true
           prior on the initial state and is the best any predictor can do at every step; the steady-state one
           (`kalman_oracle`, `kalman_run`) is its long-run limit, and is only as good once it has settled.

Scoring. The measured next tilt is the clean tilt plus sense noise that nothing in the past can predict, so the one-step
error against it is (error against the clean next tilt) + (noise). Comparisons are made on the clean part: that is the
part a predictor controls.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import block_diag, solve_discrete_are

from . import sheaf
from .graphs import Edge


# --------------------------------------------------------------------------------------------------- tanks

@dataclass(frozen=True)
class Tank:
    """A bank of modes mu_k (complex); real mu_k are plain decays, complex ones ring."""

    mus: tuple

    @staticmethod
    def diffusive(count: int, base: float = 1.0, ratio: float = 2.0) -> "Tank":
        """Real decays at timescales base, base ratio, base ratio^2, ... ticks (ratio 2: an octave ladder)."""
        taus = base * ratio ** np.arange(count)
        return Tank(tuple(complex(np.exp(-1.0 / t)) for t in taus))

    @staticmethod
    def wave(timescales, freqs) -> "Tank":
        """Damped ringing: one complex mode per (timescale in ticks, frequency in radians per tick); freq 0 is a decay."""
        return Tank(tuple(complex(np.exp(-1.0 / t + 1j * w)) for t, w in zip(timescales, freqs)))

    @staticmethod
    def with_ringing(count: int, periods, decay: float, base: float = 1.0) -> "Tank":
        """The octave ladder of `count` decays, plus one ringing mode per period (ticks), each fading over `decay`."""
        taus = list(base * 2.0 ** np.arange(count)) + [decay] * len(periods)
        return Tank.wave(taus, [0.0] * count + [2 * np.pi / T for T in periods])

    @property
    def ringing(self) -> np.ndarray:
        return np.array([abs(m.imag) > 0 for m in self.mus])

    @property
    def features(self) -> int:
        """Numbers per input component: the current reading, then 1 per decay and 2 per ringing mode."""
        return 1 + int(len(self.mus) + self.ringing.sum())

    def run(self, Y: np.ndarray, axis: int = 0) -> np.ndarray:
        """Readings with time along `axis` -> features with a new last axis. Feature 0 is y(t); the traces summarise
        y up to t - 1. Every other axis (runs, bodies, directions) gets its own copy of the tank."""
        mu = np.array(self.mus, complex)
        gain = 1.0 - np.abs(mu)
        Yt = np.moveaxis(Y, axis, 0)
        z = np.zeros(Yt.shape[1:] + (len(mu),), complex)
        out = np.empty(Yt.shape + (self.features,))
        ring = self.ringing
        for t in range(Yt.shape[0]):
            out[t, ..., 0] = Yt[t]
            out[t, ..., 1:1 + len(mu)] = z.real
            if ring.any():
                out[t, ..., 1 + len(mu):] = z[..., ring].imag
            z = mu * z + gain * Yt[t][..., None]
        return np.moveaxis(out, 0, axis if axis >= 0 else axis - 1)

    def kernels(self, lags: int) -> np.ndarray:
        """Each feature's weight on y(t - j), j = 0..lags-1: (features, lags). Shows what the tank remembers."""
        y = np.zeros(lags)
        y[0] = 1.0
        return self.run(y).T  # response at time j to a unit reading at time 0 = weight on y(t - j)


# --------------------------------------------------------------------------------------------------- frames

def spring_frames(P: np.ndarray, edges: list[Edge], gates=None) -> np.ndarray:
    """Each body's standard frame from its spring layout: (n, 2, 2) rotations, columns = the frame's axes.

    The first axis is the top eigenvector of S_v = sum of n_e n_e^T over the body's live springs (sign fixed so it
    points to +x, or +y if vertical); the second is the first turned by +90 degrees, so det R_v = +1. A body with no
    springs keeps the world frame. The frame is fixed by the pivots, so it never flips during a run.
    """
    n = len(P)
    g = np.ones(len(edges)) if gates is None else np.asarray(gates, float)
    S = np.zeros((n, 2, 2))
    for (u, v), ax, on in zip(edges, sheaf.axes(P, edges), g):
        if on:
            S[u] += np.outer(ax, ax)
            S[v] += np.outer(ax, ax)
    R = np.repeat(np.eye(2)[None], n, 0)
    for v in range(n):
        if np.abs(S[v]).max() == 0:
            continue
        w, V = np.linalg.eigh(S[v])
        a = V[:, np.argmax(w)]
        if a[0] < -1e-12 or (abs(a[0]) <= 1e-12 and a[1] < 0):
            a = -a
        R[v] = np.column_stack([a, [-a[1], a[0]]])
    return R


def to_frames(Y: np.ndarray, R: np.ndarray) -> np.ndarray:
    """World coordinates -> body frames: y~_v = R_v^T y_v. Y (..., n, 2)."""
    return np.einsum("vij,...vi->...vj", R, Y)


def from_frames(Yf: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Body frames -> world coordinates: y_v = R_v y~_v."""
    return np.einsum("vij,...vj->...vi", R, Yf)


def laplacian_in_frames(L: np.ndarray, R: np.ndarray) -> np.ndarray:
    """The sheaf Laplacian in body frames, R^T L R with R = blockdiag(R_v): the lenses between frames."""
    Rb = block_diag(*R)
    return Rb.T @ L @ Rb


# --------------------------------------------------------------------------------------------------- readouts

def lstsq(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(A, b, rcond=None)[0]


def lens_stack(F: np.ndarray, L: np.ndarray, reach: int) -> np.ndarray:
    """Own features and the Laplacian of the features (powers 1..reach). F (..., n, 2, f) -> (..., n, 2, f (1 + reach))."""
    lead, (n, d, f) = F.shape[:-3], F.shape[-3:]
    flat = F.reshape(lead + (n * d, f))
    out, cur = [F], flat
    for _ in range(reach):
        cur = np.einsum("ij,...jf->...if", L, cur)
        out.append(cur.reshape(lead + (n, d, f)))
    return np.concatenate(out, -1)


def fit_shared(F: np.ndarray, Y_next: np.ndarray, L: np.ndarray, reach: int = 1) -> np.ndarray:
    """One weight per (feature, lens power), shared by every body and both directions. F (..., n, 2, f)."""
    X = lens_stack(F, L, reach)
    return lstsq(X.reshape(-1, X.shape[-1]), Y_next.reshape(-1))


def predict_shared(F: np.ndarray, L: np.ndarray, w: np.ndarray, reach: int = 1) -> np.ndarray:
    return lens_stack(F, L, reach) @ w


def physics_features(Y: np.ndarray, L: np.ndarray) -> np.ndarray:
    """[q(t), q(t-1), (L_F q)(t)] per body and direction. Y (..., T, n, 2) -> (..., T-1, n, 2, 3), from t = 1."""
    lead, (T, n, d) = Y.shape[:-3], Y.shape[-3:]
    Lq = np.einsum("ij,...tj->...ti", L, Y.reshape(lead + (T, n * d))).reshape(Y.shape)
    return np.stack([Y[..., 1:, :, :], Y[..., :-1, :, :], Lq[..., 1:, :, :]], -1)


def neighbourhoods(n: int, edges: list[Edge], gates=None) -> list[list[int]]:
    """Each body followed by its live neighbours."""
    g = np.ones(len(edges)) if gates is None else np.asarray(gates, float)
    nb = [[v] for v in range(n)]
    for (u, v), on in zip(edges, g):
        if on:
            nb[u].append(v)
            nb[v].append(u)
    return nb


def fit_per_body(F: np.ndarray, Y_next: np.ndarray, sets: list[list[int]]) -> list[np.ndarray]:
    """Each body its own full weights on the features of the bodies in its set. F (..., n, 2, f) -> list of W_v."""
    out = []
    for v, s in enumerate(sets):
        X = F[..., s, :, :].reshape(-1, len(s) * F.shape[-2] * F.shape[-1])
        out.append(lstsq(X, Y_next[..., v, :].reshape(-1, Y_next.shape[-1])))
    return out


def predict_per_body(F: np.ndarray, Ws: list[np.ndarray], sets: list[list[int]]) -> np.ndarray:
    lead = F.shape[:-3]
    out = np.empty(lead + (F.shape[-3], F.shape[-2]))
    for v, (s, W) in enumerate(zip(sets, Ws)):
        X = F[..., s, :, :].reshape(lead + (len(s) * F.shape[-2] * F.shape[-1],))
        out[..., v, :] = X @ W
    return out


# --------------------------------------------------------------------------------------------------- references

def dense_reservoir(N: int, inputs: int, rng, radius: float = 0.98):
    """One random linear reservoir: W (N, N) scaled to spectral radius `radius`, input map scaled by 1 - radius."""
    W = rng.normal(size=(N, N))
    W *= radius / np.abs(np.linalg.eigvals(W)).max()
    Win = rng.normal(size=(N, inputs)) * (1.0 - radius)
    return W, Win


def run_dense(W: np.ndarray, Win: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Y (..., T, m) -> features (..., T, m + N): the current readings, then r(t) (driven by y up to t - 1)."""
    T = Y.shape[-2]
    r = np.zeros(Y.shape[:-2] + (W.shape[0],))
    out = np.empty(Y.shape[:-1] + (Y.shape[-1] + W.shape[0],))
    for t in range(T):
        out[..., t, :Y.shape[-1]] = Y[..., t, :]
        out[..., t, Y.shape[-1]:] = r
        r = r @ W.T + Y[..., t, :] @ Win.T
    return out


def position_index(n: int) -> np.ndarray:
    """Positions within the sheaf state (body x phase x direction): 4v and 4v + 1."""
    return np.sort(np.concatenate([4 * np.arange(n), 4 * np.arange(n) + 1]))


def rate_index(n: int) -> np.ndarray:
    return position_index(n) + 2


def simulate_noisy(Phi: np.ndarray, x0: np.ndarray, steps: int, q: float, rng) -> np.ndarray:
    """x(t+1) = Phi x(t) + w(t), w on the rates only with variance q per step. x0 (R, 4n) -> (R, steps + 1, 4n)."""
    R_, D = x0.shape
    vel = rate_index(D // 4)
    X = np.empty((R_, steps + 1, D))
    X[:, 0] = x0
    for t in range(steps):
        X[:, t + 1] = X[:, t] @ Phi.T
        X[:, t + 1, vel] += rng.normal(0.0, np.sqrt(q), (R_, len(vel)))
    return X


def simulate_driven(Phi: np.ndarray, Gamma: np.ndarray, x0: np.ndarray, U: np.ndarray, q: float, rng) -> np.ndarray:
    """`simulate_noisy` with known pushes: x(t+1) = Phi x(t) + Gamma u(t) + w(t). U (R, steps, inputs)."""
    R_, D = x0.shape
    vel = rate_index(D // 4)
    X = np.empty((R_, U.shape[1] + 1, D))
    X[:, 0] = x0
    for t in range(U.shape[1]):
        X[:, t + 1] = X[:, t] @ Phi.T + U[:, t] @ Gamma.T
        X[:, t + 1, vel] += rng.normal(0.0, np.sqrt(q), (R_, len(vel)))
    return X


def _observe_and_jolt(D: int, q: float):
    """C (the tilts are measured) and Q (rate noise q per step) for a state of D = 4n numbers."""
    n = D // 4
    C = np.zeros((2 * n, D))
    C[np.arange(2 * n), position_index(n)] = 1.0
    Q = np.zeros((D, D))
    Q[rate_index(n), rate_index(n)] = q
    return C, Q


def initial_covariance(n: int, amplitude: float, omega0: float) -> np.ndarray:
    """Covariance of `sphere.initial_states`: tilts N(0, amplitude^2), rates N(0, (omega0 amplitude)^2), independent.
    (That draw also rejects tilts beyond 0.8 rad, which is negligible at small amplitudes.)"""
    P0 = np.zeros((4 * n, 4 * n))
    P0[position_index(n), position_index(n)] = amplitude**2
    P0[rate_index(n), rate_index(n)] = (omega0 * amplitude) ** 2
    return P0


def kalman_exact(Phi: np.ndarray, q: float, s2: float, P0: np.ndarray, Y: np.ndarray):
    """The exact Kalman filter, started from the true prior x(0) ~ N(0, P0): optimal at every step, transient
    included. Y (R, T, 2n). Returns the filtered states x(t|t) (R, T, 4n), the predictions of y(t + 1) made at t
    (R, T, 2n), and the expected squared error of each prediction against the clean next tilt, per tilt (T,).
    The gains depend only on time, not on the data, so one pass serves every run."""
    R_, T, m = Y.shape
    D = Phi.shape[0]
    C, Q = _observe_and_jolt(D, q)
    x, P = np.zeros((R_, D)), P0.copy()
    Xf, pred, clean_mse = np.empty((R_, T, D)), np.empty((R_, T, m)), np.empty(T)
    for t in range(T):
        S = C @ P @ C.T + s2 * np.eye(m)
        K = P @ C.T @ np.linalg.inv(S)
        x = x + (Y[:, t] - x @ C.T) @ K.T          # x(t|t)
        P = (np.eye(D) - K @ C) @ P
        Xf[:, t] = x
        x, P = x @ Phi.T, Phi @ P @ Phi.T + Q        # x(t+1|t), P(t+1|t)
        pred[:, t] = x @ C.T
        clean_mse[t] = np.trace(C @ P @ C.T) / m
    return Xf, pred, clean_mse


def kalman_partial(Phi: np.ndarray, q: float, s2: float, P0: np.ndarray, Y: np.ndarray, observed: np.ndarray,
                   Gamma: np.ndarray | None = None, U: np.ndarray | None = None, Q_extra: np.ndarray | None = None):
    """`kalman_exact` when only some tilts are sensed (Part 3's hidden bodies): the same filter with the observation
    restricted to the tilts marked in `observed` (2n,), the others' columns of Y ignored. With known pushes (Gamma,
    U (R, T, inputs): u(t) acts over the tick after t) each prediction adds Gamma u(t); pushes it does not know are
    more noise, `Q_extra` (D, D) each tick (s_u^2 Gamma Gamma^T for torques of variance s_u^2). Returns the filtered
    states, the predictions of every tilt's next value (R, T, 2n: sensed and hidden alike) and the expected squared
    error of each sensed prediction against its clean next tilt, per tilt (T,). With every tilt sensed it is
    `kalman_exact`."""
    R_, T, m = Y.shape
    D = Phi.shape[0]
    C_all, Q = _observe_and_jolt(D, q)
    if Q_extra is not None:
        Q = Q + Q_extra
    obs = np.flatnonzero(observed)
    C = C_all[obs]
    x, P = np.zeros((R_, D)), P0.copy()
    Xf, pred, clean_mse = np.empty((R_, T, D)), np.empty((R_, T, m)), np.empty(T)
    for t in range(T):
        S = C @ P @ C.T + s2 * np.eye(len(obs))
        K = P @ C.T @ np.linalg.inv(S)
        x = x + (Y[:, t, obs] - x @ C.T) @ K.T
        P = (np.eye(D) - K @ C) @ P
        Xf[:, t] = x
        x, P = x @ Phi.T, Phi @ P @ Phi.T + Q
        if U is not None:
            x = x + U[:, t] @ Gamma.T
        pred[:, t] = x @ C_all.T
        clean_mse[t] = np.trace(C @ P @ C.T) / len(obs)
    return Xf, pred, clean_mse


def spectral_periods(Y: np.ndarray, axis: int = 1, quantiles=(0.8, 0.5, 0.2)) -> np.ndarray:
    """Periods (ticks) where the signal's power sits: the power-weighted quantiles of the periodogram's frequencies,
    pooled over every other axis (each series' mean removed). Quantiles of frequency, so 0.8 gives the shortest
    period. Used to tune ringing modes from training data alone."""
    Z = np.moveaxis(Y, axis, 0)
    Z = Z - Z.mean(axis=0)
    power = (np.abs(np.fft.rfft(Z, axis=0)) ** 2).reshape(Z.shape[0] // 2 + 1, -1).mean(axis=1)
    power[0] = 0.0
    f = np.fft.rfftfreq(Z.shape[0])
    cdf = np.cumsum(power) / power.sum()           # power up to and including each bin: reached at its upper edge
    return np.array([1.0 / np.interp(u, cdf, f + 0.5 * f[1]) for u in quantiles])


def kalman_oracle(Phi: np.ndarray, q: float, s2: float):
    """Steady-state Kalman filter for positions measured with noise s2 and rate noise q: gain, prior covariance and
    the innovation covariance (the one-step error of the best linear predictor, once settled)."""
    D = Phi.shape[0]
    C, Q = _observe_and_jolt(D, q)
    P = solve_discrete_are(Phi.T, C.T, Q, s2 * np.eye(C.shape[0]))
    S = C @ P @ C.T + s2 * np.eye(C.shape[0])
    K = P @ C.T @ np.linalg.inv(S)
    return K, C, P, S


def kalman_run(Phi: np.ndarray, K: np.ndarray, C: np.ndarray, Y: np.ndarray):
    """Filter observations Y (R, T, 2n). Returns the filtered states x(t|t) (R, T, 4n) and the predictions of
    y(t + 1) made at t, C Phi x(t|t) (R, T, 2n)."""
    R_, T, _ = Y.shape
    x = np.zeros((R_, Phi.shape[0]))
    Xf = np.empty((R_, T, Phi.shape[0]))
    for t in range(T):
        prior = x @ Phi.T
        x = prior + (Y[:, t] - prior @ C.T) @ K.T
        Xf[:, t] = x
    pred = Xf @ (C @ Phi).T
    return Xf, pred


# --------------------------------------------------------------------------------------------------- diagnostics

def gaussian_te(res_without: np.ndarray, res_with: np.ndarray) -> float:
    """Transfer entropy (nats) for Gaussian variables, from held-out residuals of the target's prediction without and
    with the source: (1/2) ln det cov(without) / det cov(with), half the Granger causality."""
    a = np.atleast_2d(np.cov(res_without.reshape(-1, res_without.shape[-1]).T))
    b = np.atleast_2d(np.cov(res_with.reshape(-1, res_with.shape[-1]).T))
    return 0.5 * float(np.linalg.slogdet(a)[1] - np.linalg.slogdet(b)[1])


def r2(pred: np.ndarray, true: np.ndarray) -> float:
    """1 - mean squared error / variance, pooled over every component."""
    return float(1.0 - ((pred - true) ** 2).mean() / ((true - true.mean(axis=tuple(range(true.ndim - 1)))) ** 2).mean())
