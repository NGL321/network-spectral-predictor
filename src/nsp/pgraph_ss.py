"""The predictive graph as a linear state-space model (Part 3): what the graph believes about vertices it cannot sense.

With linear readouts (`mu = inf`), tied or difference edges of one channel and tank reservoirs, every piece of a
predictive graph is linear, so the whole graph is one linear Gaussian state-space model in its own states. For split
vertices (copy q = vertex v, direction i), edges sending their current state over two hops (the G4 design):

    edges, a tick:   M1(t) = K x(t),   M2(t) = K^2 x(t-1)          K = sum_e w_e [a_e; b_e]^T [a_e, b_e]
    tanks:           z_q(t) = A z_q(t-1) + u [x_q(t); M1_q(t); M2_q(t)]      (one tank per input channel)
    prediction:      x^_q(t+1) = r . z_q(t) + r0                     (one readout shared by every copy)

where x(t) holds every copy's state, a_e and b_e are edge e's two (normalised) projections and w_e its gate. For a
difference edge a_e = -b_e = n_e / sqrt 2, so K is half the sheaf Laplacian of the edges' axes. As a generative model
each next state is its prediction plus an innovation of variance sigma^2:

    xi(t+1) = Phi xi(t) + kappa + Gamma eps(t+1),       xi = [z; x],   eps ~ N(0, sigma^2 I)

    Phi = [[A + B1 R, B2], [R, 0]],   kappa = [B1 1 r0; 1 r0],   Gamma = [B1; I]

with B1 x(t) the tanks' input from the current states, B2 x(t-1) the late second hop's, and R = I (x) r. A sensed copy
is observed exactly (the graph is clamped to its reading); a hidden copy is not. The Kalman filter on this model is
then the graph's own inference: what it believes about the hidden copies given everything it has sensed, with the
precisions carried from tick to tick. With every copy sensed it is the teacher-forced pass itself.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from . import pgraph as pg


@dataclass
class LinearGraph:
    """A predictive graph with linear readouts, as matrices. Q copies, N tank states per channel, C channels."""

    A: np.ndarray        # (S, S) tank recursion, S = Q C N
    B1: np.ndarray       # (S, Q) tanks' input from x(t)
    B2: np.ndarray       # (S, Q) tanks' input from x(t-1) (the late second hop), zeros with one hop
    R: np.ndarray        # (Q, S) every copy's readout
    r0: float            # the readout's constant
    K: np.ndarray        # (Q, Q) the first hop: M1 = K x
    Bu: np.ndarray       # (S, Q) tanks' input from each copy's command (zeros without commands)
    Q: int
    N: int
    C: int

    @property
    def S(self) -> int:
        return self.A.shape[0]


def coupling(spec: pg.Spec, p: pg.Params, mask=None) -> np.ndarray:
    """K, the first hop's map from every copy's state to every copy's message: M1 = K x. (n d, n d)"""
    if spec.k != 1 or spec.config not in ("tied", "diff"):
        raise ValueError("the linear model is built for tied or difference edges of one channel")
    Pa, Pb, _, _ = (t.detach().numpy() for t in pg.projections(p, spec.config))
    w = np.ones(spec.m) if mask is None else np.asarray(mask.detach() if torch.is_tensor(mask) else mask, float)
    n, d = spec.n, spec.d
    K = np.zeros((n * d, n * d))
    for j, (a, b) in enumerate(spec.ends):
        a, b = int(a), int(b)
        ab = np.concatenate([Pa[j, 0], Pb[j, 0]])                  # [a_e, b_e], (2d,)
        idx = np.r_[a * d:(a + 1) * d, b * d:(b + 1) * d]
        K[np.ix_(idx, idx)] += w[j] * np.outer(ab, ab)
    return K


def linear_graph(g: pg.Graph, Rv: torch.Tensor, params: pg.Params | None = None, mask=None) -> LinearGraph:
    """The graph `g` (split vertices, tank reservoirs, send "now", one or two hops) with the readout Rv (as `forward`
    returns it, linear: `mu = inf`) as a `LinearGraph`."""
    if not g.split or g.send != "now" or g.Gv.dim() != 3:
        raise ValueError("the linear model is built for split vertices, tanks, and edges that send their state")
    p = params if params is not None else g.params
    tank = g.vertex_reservoirs[0]                      # kron(I, one channel's tank): read one channel's block back
    hops = g.hops if g.spec is not None else 0
    C = 1 + hops + int(g.commands)                     # the reading, one message per hop, then the command
    if tank.U.shape[1] != 2 * C:
        raise ValueError("the vertex tanks read the reading, one message per hop and the command, each as an ON/OFF pair")
    N = tank.W.shape[0] // tank.U.shape[1]
    Wc, uc = tank.W[:N, :N], tank.U[:N, 0]
    Q = g.spec.n * g.spec.d if g.spec is not None else Rv.shape[0]
    r = Rv[0, :C * N, 0].detach().numpy()              # the linear block, channel by channel (`linear_first`)
    r0 = float(Rv[0, C * N, 0])
    if not np.allclose(Rv[0, C * N + 1:, 0].detach().numpy(), 0.0):
        raise ValueError("the readout must be linear (mu = inf)")
    A = np.kron(np.eye(Q * C), Wc)
    K = coupling(g.spec, p, mask) if g.spec is not None else np.zeros((Q, Q))
    B1, B2, Bu = np.zeros((Q * C * N, Q)), np.zeros((Q * C * N, Q)), np.zeros((Q * C * N, Q))
    for q in range(Q):
        base = q * C * N
        B1[base:base + N, q] = uc                                         # the reading
        if hops >= 1:
            B1[base + N:base + 2 * N] = np.outer(uc, K[q])               # the first hop, now
        if hops == 2:
            B2[base + 2 * N:base + 3 * N] = np.outer(uc, (K @ K)[q])     # the second hop, a tick late
        if g.commands:
            Bu[base + (C - 1) * N:base + C * N, q] = uc                     # its own command
    R = np.kron(np.eye(Q), r[None, :])
    return LinearGraph(A, B1, B2, R, r0, K, Bu, Q, N, C)


def commanded(lg: LinearGraph, actuated) -> np.ndarray:
    """Which tank states can ever be other than zero when only the copies `actuated` are commanded: all but the
    command channels of the others (nothing else drives them). (S,) bool."""
    keep = np.ones(lg.S, bool)
    if not np.any(lg.Bu):
        return keep
    for q in range(lg.Q):
        if q not in set(actuated):
            base = q * lg.C * lg.N + (lg.C - 1) * lg.N
            keep[base:base + lg.N] = False
    return keep


def restrict(lg: LinearGraph, keep: np.ndarray) -> LinearGraph:
    """The same graph on the tank states marked in `keep` alone: exact while the others stay zero (`commanded`).
    Its N and C still describe the full layout, a copy's channels C N states."""
    k = np.asarray(keep, bool)
    return LinearGraph(lg.A[np.ix_(k, k)], lg.B1[k], lg.B2[k], lg.R[:, k], lg.r0, lg.K, lg.Bu[k], lg.Q, lg.N, lg.C)


def teacher_forced(lg: LinearGraph, X: np.ndarray, U: np.ndarray | None = None) -> np.ndarray:
    """Every copy's prediction when every state is known (the teacher-forced pass, one tick at a time).
    X, U (runs, Q, T) -> predictions (runs, Q, T): index t predicts t + 1."""
    runs, Q, T = X.shape
    z = np.zeros((runs, lg.S))
    prev = np.zeros((runs, Q))
    out = np.empty((runs, Q, T))
    for t in range(T):
        z = z @ lg.A.T + X[:, :, t] @ lg.B1.T + prev @ lg.B2.T
        if U is not None:
            z = z + U[:, :, t] @ lg.Bu.T
        prev = X[:, :, t]
        out[:, :, t] = z @ lg.R.T + lg.r0
    return out


def model(lg: LinearGraph):
    """The generative form: Phi, kappa, Gamma of xi(t+1) = Phi xi(t) + kappa + Gamma eps(t+1), xi = [z; x]."""
    S, Q = lg.S, lg.Q
    Phi = np.zeros((S + Q, S + Q))
    Phi[:S, :S] = lg.A + lg.B1 @ lg.R
    Phi[:S, S:] = lg.B2
    Phi[S:, :S] = lg.R
    kappa = np.concatenate([lg.B1 @ np.full(Q, lg.r0), np.full(Q, lg.r0)])
    Gamma = np.vstack([lg.B1, np.eye(Q)])
    return Phi, kappa, Gamma


def innovations(Y, yhat, burn: int) -> np.ndarray:
    """The innovations' variance tick by tick, measured on runs the graph predicted teacher-forced: entry t is the mean
    squared error of x(t) given everything before it, for t = 1 .. burn, and the last entry the mean over every later
    tick. While the tanks fill, the predictions are far worse than once they are full (the reason for the burn), and a
    filter that took them at the later precision would credit those early errors to whatever it cannot see.
    Y, yhat (runs, ..., T) as `forward` returns them, index t of yhat predicting t + 1."""
    err = ((Y[..., 1:] - yhat[..., :-1]) ** 2).mean(dim=tuple(range(Y.dim() - 1))).detach().numpy()   # t: x(t + 1)
    return np.concatenate([[np.nan], err[:burn], [err[burn:].mean()]])


def kalman(lg: LinearGraph, X: np.ndarray, sensed: np.ndarray, sigma2, prior: float,
           steady_after: int | None = None, U: np.ndarray | None = None):
    """The graph's own inference: the Kalman filter on its model, every sensed copy observed exactly, the rest hidden.
    X (runs, Q, T): the copies' readings (hidden copies' entries are ignored). sensed (Q,) bool. sigma2: the
    innovations' variance, one number, or a profile (`innovations`) whose entry t serves tick t and whose last entry
    serves every later tick; prior: the variance of every copy's first state. The covariance recursion does not depend
    on the data, so it runs once for every run, and stops changing once it has converged on the last variance (or
    after `steady_after` ticks). Known commands U (runs, Q, T) enter the tanks at their own tick, as in
    `teacher_forced`. Returns (predictions (runs, Q, T): every copy's predicted next state given the sensed past,
    index t predicting t + 1; estimates (runs, Q, T): every copy's filtered state, the sensed ones their readings)."""
    Phi, kappa, Gamma = model(lg)
    S, Q = lg.S, lg.Q
    D = S + Q
    obs = np.flatnonzero(sensed)
    runs, _, T = X.shape
    Cx = np.zeros((len(obs), D))
    Cx[np.arange(len(obs)), S + obs] = 1.0
    prof = np.atleast_1d(np.asarray(sigma2, float))
    GG = Gamma @ Gamma.T
    Qn = prof[-1] * GG
    # t = 0: the tanks hold the first states only; x(0) ~ N(r0 1, prior I) before the first readings
    mean = np.zeros((runs, D))
    mean[:, S:] = lg.r0
    mean[:, :S] = mean[:, S:] @ lg.B1.T + (0.0 if U is None else U[:, :, 0] @ lg.Bu.T)
    Ginit = np.vstack([lg.B1, np.eye(Q)])
    P = prior * Ginit @ Ginit.T
    pred, est = np.empty((runs, Q, T)), np.empty((runs, Q, T))
    gain, converged = None, False
    for t in range(T):
        if t > 0:
            mean = mean @ Phi.T + kappa
            if U is not None:
                mean[:, :S] += U[:, :, t] @ lg.Bu.T
            if not converged:
                P = Phi @ P @ Phi.T + (prof[t] * GG if t < len(prof) - 1 else Qn)
        if not converged:
            Sinn = Cx @ P @ Cx.T
            new_gain = np.linalg.solve(Sinn, Cx @ P).T                 # (D, observed)
            Pn = P - new_gain @ Cx @ P
            P = 0.5 * (Pn + Pn.T)
            if gain is not None and t >= len(prof) - 1 and (
                    np.abs(new_gain - gain).max() < 1e-10 * max(1.0, np.abs(gain).max())
                    or (steady_after is not None and t >= steady_after)):
                converged = True
            gain = new_gain
        mean = mean + (X[:, obs, t] - mean[:, S + obs]) @ gain.T
        est[:, :, t] = mean[:, S:]
        pred[:, :, t] = mean[:, :S] @ lg.R.T + lg.r0
    return pred, est


def smooth(lg: LinearGraph, X: np.ndarray, sensed: np.ndarray, sigma2, prior: float, U: np.ndarray | None = None):
    """The graph's own smoother (Rauch, Tung and Striebel): every copy's state given all the sensed readings of a run,
    before and after it, for learning from runs already recorded (`kalman` is the estimate online). The same model
    and arguments as `kalman`. The smoother's gains, like the filter's, do not depend on the data: they are kept tick
    by tick while the covariances still change and are one matrix after. Returns the estimates (runs, Q, T)."""
    Phi, kappa, Gamma = model(lg)
    S, Q = lg.S, lg.Q
    D = S + Q
    obs = np.flatnonzero(sensed)
    runs, _, T = X.shape
    Cx = np.zeros((len(obs), D))
    Cx[np.arange(len(obs)), S + obs] = 1.0
    prof = np.atleast_1d(np.asarray(sigma2, float))
    GG = Gamma @ Gamma.T
    Qn = prof[-1] * GG
    mean = np.zeros((runs, D))
    mean[:, S:] = lg.r0
    mean[:, :S] = mean[:, S:] @ lg.B1.T + (0.0 if U is None else U[:, :, 0] @ lg.Bu.T)
    Ginit = np.vstack([lg.B1, np.eye(Q)])
    P = prior * Ginit @ Ginit.T
    mf, mp = np.empty((T, runs, D)), np.empty((T, runs, D))
    back = []                                   # back[t]: the smoother's gain from tick t + 1 to tick t
    gain, converged = None, False
    for t in range(T):
        if t > 0:
            mean = mean @ Phi.T + kappa
            if U is not None:
                mean[:, :S] += U[:, :, t] @ lg.Bu.T
            if not converged:
                Pp = Phi @ P @ Phi.T + (prof[t] * GG if t < len(prof) - 1 else Qn)
                back.append(np.linalg.lstsq(Pp, Phi @ P, rcond=1e-12)[0].T)     # P_f(t-1) Phi^T P_p(t)^-1
                P = Pp
        mp[t] = mean
        if not converged:
            new_gain = np.linalg.solve(Cx @ P @ Cx.T, Cx @ P).T
            Pn = P - new_gain @ Cx @ P
            P = 0.5 * (Pn + Pn.T)
            if gain is not None and t >= len(prof) - 1 and \
                    np.abs(new_gain - gain).max() < 1e-10 * max(1.0, np.abs(gain).max()):
                converged = True
            gain = new_gain
        mean = mean + (X[:, obs, t] - mean[:, S + obs]) @ gain.T
        mf[t] = mean
    steady = np.linalg.lstsq(Phi @ P @ Phi.T + Qn, Phi @ P, rcond=1e-12)[0].T
    out = np.empty((runs, Q, T))
    ms = mf[T - 1]
    out[:, :, T - 1] = ms[:, S:]
    for t in range(T - 2, -1, -1):
        J = back[t] if t < len(back) else steady
        ms = mf[t] + (ms - mp[t + 1]) @ J.T
        out[:, :, t] = ms[:, S:]
    return out


# --------------------------------------------------------------------------------------------------- learning through inference

def _structure(g: pg.Graph):
    """What does not change while the graph learns: one channel's tank (Wc, uc), N, C, Q, hops, the edges' ends."""
    tank = g.vertex_reservoirs[0]
    hops = g.hops if g.spec is not None else 0
    C = 1 + hops + int(g.commands)
    N = tank.W.shape[0] // tank.U.shape[1]
    Q = g.spec.n * g.spec.d
    return tank.W[:N, :N], tank.U[:N, 0], N, C, Q, hops


def torch_model(g: pg.Graph, theta: torch.Tensor, r: torch.Tensor, r0: torch.Tensor):
    """`model` written in torch, differentiable in the difference edges' angles theta (m,), the shared readout's
    linear weights r (C N) and its constant r0: Phi and kappa of xi(t+1) = Phi xi(t) + kappa + Gamma eps."""
    if g.commands:
        raise ValueError("written for graphs without commands")
    Wc, uc, N, C, Q, hops = _structure(g)
    dt = torch.float64
    Wc, uc = torch.as_tensor(Wc, dtype=dt), torch.as_tensor(uc, dtype=dt)
    nvec = torch.stack([torch.cos(theta), torch.sin(theta)], 1)                  # (m, 2)
    d = g.spec.d
    K = torch.zeros(Q, Q, dtype=dt)
    for j, (a, b) in enumerate(g.spec.ends):
        a, b = int(a), int(b)
        blk = 0.5 * torch.outer(nvec[j], nvec[j])                                 # [a; b] = [n; -n] / sqrt 2
        ia, ib = slice(a * d, (a + 1) * d), slice(b * d, (b + 1) * d)
        K = K.index_put((torch.arange(Q)[ia, None], torch.arange(Q)[None, ia]), blk, accumulate=True)
        K = K.index_put((torch.arange(Q)[ib, None], torch.arange(Q)[None, ib]), blk, accumulate=True)
        K = K.index_put((torch.arange(Q)[ia, None], torch.arange(Q)[None, ib]), -blk, accumulate=True)
        K = K.index_put((torch.arange(Q)[ib, None], torch.arange(Q)[None, ia]), -blk, accumulate=True)
    eye = torch.eye(Q, dtype=dt)
    chan = lambda c: torch.kron(eye, torch.kron(torch.eye(C, dtype=dt)[:, c:c + 1], uc[:, None]))   # (Q C N, Q)
    B1 = chan(0) + (chan(1) @ K if hops >= 1 else 0.0)
    B2 = chan(2) @ K @ K if hops == 2 else torch.zeros(Q * C * N, Q, dtype=dt)
    A = torch.kron(torch.eye(Q * C, dtype=dt), Wc)
    R = torch.kron(eye, r[None, :])
    S = A.shape[0]
    Phi = torch.cat([torch.cat([A + B1 @ R, B2], 1), torch.cat([R, torch.zeros(Q, Q, dtype=dt)], 1)], 0)
    ones = torch.ones(Q, dtype=dt)
    kappa = torch.cat([B1 @ ones * r0, ones * r0])
    return Phi, kappa, B1, S


def gains(lg: LinearGraph, sensed: np.ndarray, sigma2, prior: float, T: int) -> list:
    """The filter's gains tick by tick (`kalman`'s), until they stop changing; the last serves every later tick."""
    Phi, _, Gamma = model(lg)
    S, Q = lg.S, lg.Q
    D = S + Q
    obs = np.flatnonzero(sensed)
    Cx = np.zeros((len(obs), D))
    Cx[np.arange(len(obs)), S + obs] = 1.0
    prof = np.atleast_1d(np.asarray(sigma2, float))
    GG = Gamma @ Gamma.T
    Ginit = np.vstack([lg.B1, np.eye(Q)])
    P = prior * Ginit @ Ginit.T
    out = []
    for t in range(T):
        if t > 0:
            P = Phi @ P @ Phi.T + (prof[t] if t < len(prof) - 1 else prof[-1]) * GG
        G = np.linalg.solve(Cx @ P @ Cx.T, Cx @ P).T
        Pn = P - G @ Cx @ P
        P = 0.5 * (Pn + Pn.T)
        if out and t >= len(prof) - 1 and np.abs(G - out[-1]).max() < 1e-10 * max(1.0, np.abs(G).max()):
            break
        out.append(G)
    return out


def sensed_error(g: pg.Graph, theta, r, r0, X: torch.Tensor, sensed: np.ndarray, G: list, burn: int,
                 U: torch.Tensor | None = None):
    """The sensed copies' one-step prediction error through the graph's own filter (its gains `G` held fixed), mean
    over runs, sensed copies and the ticks after `burn`: what the graph predicts of what it senses, with what it
    cannot sense inferred tick by tick. Differentiable in theta, r and r0. X (runs, Q, T) readings; with commands,
    U (runs, Q, T) the copies' known commands, entering their last channel at their own tick (as in `kalman`).

    The tanks are one small recursion per copy and channel and the readout is shared, so a tick costs Q C N^2, not
    D^2: z' = A z + B1 x^ + B2 x with x^ = R z + r0, B1 x^ writing x^ into each copy's first channel and K x^ into its
    second, B2 x writing K^2 x into its third. `torch_model` builds the same matrices whole."""
    if g.commands and U is None:
        raise ValueError("a graph that reads its commands needs them (U)")
    Wc, uc, N, C, Q, hops = _structure(g)
    dt = torch.float64
    Wc, uc = torch.as_tensor(Wc, dtype=dt), torch.as_tensor(uc, dtype=dt)
    K = _coupling_torch(g, theta, Q)
    K2 = K @ K
    obs = torch.as_tensor(np.flatnonzero(sensed))
    runs, _, T = X.shape
    S = Q * C * N
    Gz = [torch.as_tensor(x[:S]) for x in G]
    Gx = [torch.as_tensor(x[S:]) for x in G]

    zero = torch.zeros(runs, Q, dtype=dt)

    def write(xhat, xprev, t):
        cols = [xhat, xhat @ K.T] + ([xprev @ K2.T] if hops == 2 else [])
        if g.commands:
            cols.append(torch.as_tensor(U[:, :, t], dtype=dt))           # the command of this tick, known
        return torch.stack(cols, 2)[..., None] * uc                    # (runs, Q, C, N)

    x = torch.ones(runs, Q, dtype=dt) * r0                             # x(0) ~ N(r0 1, prior I)
    z = write(x, zero, 0)
    keep = torch.zeros(C, dtype=dt)                                    # at t = 0 the tanks hold the first states only,
    keep[0] = 1.0                                                      # and the first command
    if g.commands:
        keep[C - 1] = 1.0
    z = z * keep[None, None, :, None]
    total, count = 0.0, 0
    for t in range(T):
        if t > 0:
            xhat = torch.einsum("bqk,k->bq", z.reshape(runs, Q, C * N), r) + r0
            z = torch.einsum("ij,bqcj->bqci", Wc, z) + write(xhat, x, t)
            x = xhat
        e = X[:, obs, t] - x[:, obs]
        if t > burn:
            total = total + (e ** 2).sum()
            count += e.numel()
        j = min(t, len(G) - 1)
        z = z + (e @ Gz[j].T).reshape(runs, Q, C, N)
        x = x + e @ Gx[j].T
    return total / count


def _coupling_torch(g: pg.Graph, theta: torch.Tensor, Q: int) -> torch.Tensor:
    """K of `coupling`, from the difference edges' angles, differentiable."""
    d = g.spec.d
    nvec = torch.stack([torch.cos(theta), torch.sin(theta)], 1)
    K = torch.zeros(Q, Q, dtype=torch.float64)
    idx = torch.arange(Q)
    for j, (a, b) in enumerate(g.spec.ends):
        a, b = int(a), int(b)
        blk = 0.5 * torch.outer(nvec[j], nvec[j])
        ia, ib = idx[a * d:(a + 1) * d], idx[b * d:(b + 1) * d]
        for u, v, sgn in ((ia, ia, 1.0), (ib, ib, 1.0), (ia, ib, -1.0), (ib, ia, -1.0)):
            K = K.index_put((u[:, None], v[None, :]), sgn * blk, accumulate=True)
    return K
