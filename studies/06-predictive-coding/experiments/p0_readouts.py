"""P0: the readouts run themselves. With every body sensed and the restriction maps told (the true axes), can the
vertices' readouts be learned by local rules, one tick at a time, as well as in closed form? And what does predicting a
path, rather than the next tick, give a readout on a fixed reservoir?

The graph is S0's along the true axes (split vertices, two hops, R1w's ringing tank, a linear readout shared by every
vertex, as S0's `true` arm). Every copy q (one body's tilt in one direction) runs a fixed tank on three inputs: its own
reading, the first hop's message (K x now) and the second hop's (K^2 x a tick late), C = 3 channels of N states each:

    z_q(t) = W z_q(t-1) + u (input_q(t)),        xhat_q(t+1) = r . z_q(t) + r0

Only r and r0 are learned. With every body sensed the tank states are the same whatever the readout, so each arm below
is one regression problem solved a different way.

Learning, one tick at a time (the predictive-coding form: after the senses arrive, each readout moves by its own error
times the tank state that made the prediction):
  closed      the closed-form ridge readout (S0's), the ridge chosen on the last 4 training runs: the reference
  delta       the delta rule, normalized: r += step * e_q z_q / |z|^2, one tick at a time through the 20 training
              runs in order, from zero; shared (one readout, every copy's error) and per vertex (each copy its own);
              and scaled, each input first divided by its own running RMS (still local to the synapse)
  rls         recursive least squares, each readout keeping the inverse of its own input covariance: local to the
              vertex though not to the synapse; it equals the closed form after one pass (an identity check)

Horizons (each column of a path its own readout, solved in closed form, ridge chosen per column):
  forward     x(t+k) read from z(t), k = 1..path: against the exact filter's k-tick prediction, and against the
              one-step readout rolled forward k ticks (the whole graph on its own predictions, S7b)
  centered    also x(t-k), k = 1..path: how much of its own past the tank holds (error over the sense noise; below 1
              the readout recovers the past better than its own reading did)
  tied        one readout learned from the errors of its own path: each vertex rolls itself forward 8 ticks on its
              own predictions while its neighbours stay pinned to their readings (local), every horizon weighed by
              the inverse of its error at the start; L-BFGS from the closed-form readout, on the training runs

Scores, on the 10 test runs after the burn: the error variance on the clean next tilt over the exact Kalman filter's
(one tick), and the whole graph rolled forward h ticks over the exact filter's h-tick prediction.
"""

from __future__ import annotations

import time

import numpy as np
import torch
from common import finished, main
from g1_memory import data, tank_reference
from g3s_true_axes import true_params

from nsp import config, sheaf
from nsp import pgraph as pg
from nsp import pgraph_ss as ss
from nsp import reservoir as rs

# --------------------------------------------------------------------------------------------------- the world


def world(cfg, seed, k, q):
    """S0's layout k of `seed` at level q, the graph told the true axes, its tanks run over every run. Returns what
    every arm needs: tank states Z (runs, T, Q, C N), readings X (runs, T, Q), clean tilts, the exact filter."""
    p = cfg["p0"]
    w = config.world_from(cfg)
    b, sigma, n, T = p["burn"], p["noise"] * p["amplitude"], p["n"], p["steps"]
    ntr, nte = p["train_runs"], p["test_runs"]
    fit, val = slice(0, ntr - p["val_runs"]), slice(ntr - p["val_runs"], ntr)
    train = slice(0, ntr)
    lrng = np.random.default_rng([seed, k])
    P = sheaf.layout(n, lrng, p["box"], p["min_sep"])
    edges = sheaf.add_chords(P, sheaf.angular_ring(P), p["chords"], lrng)
    springs = [tuple(sorted(e)) for e in edges]
    Phi = sheaf.exact_step(w, P, edges)
    P0 = rs.initial_covariance(n, p["amplitude"], w.omega0)
    i = p["r1_levels"].index(q)
    _, Ytr = data(w, P, edges, p, q, ntr, np.random.default_rng([seed, k, i, 0]))
    Xte, Yte = data(w, P, edges, p, q, nte, np.random.default_rng([seed, k, i, 1]))
    _, mus = tank_reference(P, edges, Ytr, Yte, b, p)
    Y = torch.from_numpy(np.concatenate([Ytr, Yte]).transpose(0, 2, 3, 1).copy())       # (runs, n, d, T)
    g = pg.Graph.make(pg.Spec.build(n, springs, "diff", 2, p["r"], 0), n, 2, T, np.random.default_rng(0),
                      p["reservoir"], tuple(mus) + (0j,), share=p["share"], split=p["split"], hops=2, send="now",
                      mu=float("inf"))
    g.params = true_params(g.spec, P)
    pg.select_ridge(g, Y[train], fit, val, b, pg.FINE_RIDGES)
    with torch.no_grad():
        out = g.forward(Y, train, b)
    lg = ss.linear_graph(g, out["Rv"])
    Q = 2 * n
    X = Y.numpy().reshape(ntr + nte, Q, T).transpose(0, 2, 1).copy()                   # (runs, T, Q)
    Z = tanks(lg, X)
    clean = Xte[..., rs.position_index(n)].reshape(nte, T, Q)                           # (test runs, T, Q)
    Xf, _, _ = rs.kalman_exact(Phi, q, sigma**2, P0, Yte.reshape(nte, T, -1))           # filtered at t
    yhat = out["yhat"].numpy().reshape(ntr + nte, Q, T).transpose(0, 2, 1)
    return {"p": p, "b": b, "sigma": sigma, "lg": lg, "X": X, "Z": Z, "clean": clean, "Xf": Xf, "Phi": Phi,
            "pos": rs.position_index(n), "lam": float(g.lam), "yhat_graph": yhat, "ntr": ntr, "nte": nte, "Q": Q, "T": T}


def inputs(lg, X):
    """Each copy's three tank inputs, teacher-forced: its reading, the first hop (K x now) and the second (K^2 x a tick
    late). X (runs, T, Q) -> (runs, T, Q, 3)."""
    K, K2 = lg.K, lg.K @ lg.K
    late = np.concatenate([np.zeros_like(X[:, :1]), X[:, :-1]], 1)
    return np.stack([X, X @ K.T, late @ K2.T], -1)


def tank_params(lg):
    W = lg.A[:lg.N, :lg.N]
    u = lg.B1[:lg.N, 0]
    return W, u


def tanks(lg, X):
    """The tank states of every copy, teacher-forced: (runs, T, Q, C N), channel by channel as `linear_graph` lays
    them out (so lg.R's block per copy reads them)."""
    W, u = tank_params(lg)
    I = inputs(lg, X)
    runs, T, Q, C = I.shape
    z = np.zeros((runs, Q, C, lg.N))
    Z = np.empty((runs, T, Q, C * lg.N))
    for t in range(T):
        z = z @ W.T + I[:, t, :, :, None] * u
        Z[:, t] = z.reshape(runs, Q, C * lg.N)
    return Z


def with_one(Z):
    return np.concatenate([Z, np.ones(Z.shape[:-1] + (1,))], -1)


# --------------------------------------------------------------------------------------------------- scores


def score_one(S, pred):
    """One tick: pred (test runs, T, Q), index t predicting t + 1; error variance on the clean next tilt after the burn
    over the exact filter's. Returns (ratio, exact's error over sigma^2)."""
    b = S["b"]
    xe = S["Xf"] @ S["Phi"].T                                                          # x(t+1 | t)
    exact = xe[..., S["pos"]].reshape(pred.shape)
    e_model = ((pred[:, b:-1] - S["clean"][:, b + 1:]) ** 2).mean()
    e_exact = ((exact[:, b:-1] - S["clean"][:, b + 1:]) ** 2).mean()
    return float(e_model / e_exact), float(e_exact / S["sigma"] ** 2)


def exact_ahead(S, k):
    """The exact filter's k-tick prediction from each tick: (test runs, T, Q), index t predicting t + k."""
    xk = S["Xf"] @ np.linalg.matrix_power(S["Phi"], k).T
    return xk[..., S["pos"]].reshape(S["clean"].shape)


def score_ahead(S, pred, k):
    """pred (test runs, T, Q), index t predicting t + k: over the exact filter's k-tick error, t from the burn."""
    b = S["b"]
    ex = exact_ahead(S, k)
    e_model = ((pred[:, b:-k] - S["clean"][:, b + k:]) ** 2).mean()
    e_exact = ((ex[:, b:-k] - S["clean"][:, b + k:]) ** 2).mean()
    return float(e_model / e_exact)


# --------------------------------------------------------------------------------------------------- learning


def ridge(F, Y, lam):
    """S0's closed form (`pg.solve`): (G + lam mean(diag G) I)^-1 F^T Y over the rows given. F (rows, f), Y (rows,)."""
    G = F.T @ F
    return np.linalg.solve(G + lam * np.trace(G) / G.shape[0] * np.eye(G.shape[0]), F.T @ Y)


def rows(S, runs, lag=1):
    """Training rows: features at t (b .. T-1-lag) and targets at t + lag, every copy. Negative lag reads the past."""
    b, F = S["b"], with_one(S["Z"][runs])
    T = F.shape[1]
    if lag > 0:
        return F[:, b:T - lag], S["X"][runs][:, b + lag:]
    return F[:, b:], S["X"][runs][:, b + lag:T + lag]


def closed(S, lag=1, shared=True, choose=True):
    """The closed-form readout for x(t + lag), the ridge chosen on the last val runs (FINE_RIDGES) then solved on all
    the training runs, as S0 chooses. Returns (weights: (f,) shared or (Q, f), ridge)."""
    p = S["p"]
    fit, val, train = slice(0, S["ntr"] - p["val_runs"]), slice(S["ntr"] - p["val_runs"], S["ntr"]), slice(0, S["ntr"])
    grid = pg.FINE_RIDGES if choose else [S["lam"]]

    def solve(runs, lam):
        F, Y = rows(S, runs, lag)
        if shared:
            return ridge(F.reshape(-1, F.shape[-1]), Y.reshape(-1), lam)
        return np.stack([ridge(F[:, :, q].reshape(-1, F.shape[-1]), Y[:, :, q].reshape(-1), lam)
                         for q in range(S["Q"])])

    if len(grid) > 1:
        Fv, Yv = rows(S, val, lag)
        errs = [float(((apply(solve(fit, lam), Fv) - Yv) ** 2).mean()) for lam in grid]
        lam = grid[int(np.argmin(errs))]
    else:
        lam = grid[0]
    return solve(train, lam), lam


def apply(r, F):
    """Readout r ((f,) shared or (Q, f)) on features F (..., Q, f) -> (..., Q)."""
    return F @ r if r.ndim == 1 else np.einsum("...qf,qf->...q", F, r)


def delta(S, shared, step, passes, scaled=False, memory=1000.0):
    """The normalized delta rule, one tick at a time through the training runs in order, from zero. `scaled`: each input
    first divided by its own running RMS (a per-synapse rescaling, decay `memory` ticks). Returns the readout after each
    pass, in the raw inputs' terms."""
    b, F, X = S["b"], with_one(S["Z"][:S["ntr"]]), S["X"][:S["ntr"]]
    f = F.shape[-1]
    r = np.zeros(f) if shared else np.zeros((S["Q"], f))
    ms = np.ones(f) if shared else np.ones((S["Q"], f))
    first = True
    after = []
    for _ in range(passes):
        for run in range(S["ntr"]):
            for t in range(b, F.shape[1] - 1):
                z, y = F[run, t], X[run, t + 1]                       # (Q, f), (Q,)
                if scaled:
                    sq = (z * z).mean(0) if shared else z * z
                    ms = sq if first else ms + (sq - ms) / memory
                    first = False
                    z = z / np.sqrt(ms + 1e-30)
                if shared:
                    e = y - z @ r
                    r = r + step * (e @ z) / (np.sum(z * z) + 1e-12)
                else:
                    e = y - np.einsum("qf,qf->q", z, r)
                    r = r + step * e[:, None] * z / (np.sum(z * z, 1, keepdims=True) + 1e-12)
        after.append(r / np.sqrt(ms + 1e-30) if scaled else r.copy())
    return after


def conditioning(S):
    """The shared readout's inputs over the training rows: the condition number of their second-moment matrix, raw
    and with each input scaled to unit RMS."""
    F = with_one(S["Z"][:S["ntr"]])[:, S["b"]:-1].reshape(-1, S["Z"].shape[-1] + 1)
    G = F.T @ F / len(F)
    ev = np.linalg.eigvalsh(G)
    d = np.sqrt(np.diag(G))
    evs = np.linalg.eigvalsh(G / np.outer(d, d))
    return {"raw": float(ev[-1] / ev[0]), "scaled": float(evs[-1] / evs[0])}


def rls(S, lam):
    """Recursive least squares for the shared readout, its prior the closed form's ridge (lam times the mean diagonal
    of the training rows' Gram matrix): after one pass it is the closed form."""
    b, F, X = S["b"], with_one(S["Z"][:S["ntr"]]), S["X"][:S["ntr"]]
    Fr = F[:, b:-1].reshape(-1, F.shape[-1])
    G = Fr.T @ Fr
    Pm = np.eye(G.shape[0]) / (lam * np.trace(G) / G.shape[0])
    r = np.zeros(G.shape[0])
    for run in range(S["ntr"]):
        for t in range(b, F.shape[1] - 1):
            for q in range(S["Q"]):
                z, y = F[run, t, q], X[run, t + 1, q]
                Pz = Pm @ z
                gain = Pz / (1.0 + z @ Pz)
                r = r + gain * (y - z @ r)
                Pm = Pm - np.outer(gain, Pz)
    return r


# --------------------------------------------------------------------------------------------------- rolling


def rolled(S, r, horizons, start_every):
    """The whole graph run on its own predictions from teacher-forced tank states at each start (every copy rolled, as
    S7b): index j of the result is the prediction j ticks ahead. Returns {h: ratio to the exact filter's h-tick error}."""
    lg, b, T = S["lg"], S["b"], S["T"]
    H = max(horizons)
    W, u = tank_params(lg)
    K, K2 = lg.K, lg.K @ lg.K
    te = slice(S["ntr"], S["ntr"] + S["nte"])
    Zt, Xt = S["Z"][te], S["X"][te]
    starts = np.arange(b, T - H, start_every)
    nr, ns, Q, C, N = Zt.shape[0], len(starts), S["Q"], lg.C, lg.N
    z = Zt[:, starts].reshape(nr, ns, Q, C, N)
    prev = Xt[:, starts]                                   # x(t0): read; later ticks take the predictions
    preds = np.empty((nr, ns, H, Q))
    for j in range(H):
        f = np.concatenate([z.reshape(nr, ns, Q, C * N), np.ones((nr, ns, Q, 1))], -1)
        x = apply(r, f)                                    # x(t0 + j + 1)
        preds[:, :, j] = x
        inp = np.stack([x, x @ K.T, prev @ K2.T], -1)      # the second hop reads the tick before
        z = z @ W.T + inp[..., None] * u
        prev = x
    out = {}
    for h in horizons:
        truth = S["clean"][:, starts + h]
        ex = exact_ahead(S, h)[:, starts]
        out[str(h)] = float(((preds[:, :, h - 1] - truth) ** 2).mean() / ((ex - truth) ** 2).mean())
    return out


def tied(S, r0, ahead, stride, iterations):
    """One shared readout learned from the errors of each vertex's own path: from teacher-forced tank states at each
    start, the copy rolls itself forward `ahead` ticks on its own predictions while every other copy stays at its
    reading (in its messages too); each horizon's error weighed by the inverse of its mean at the start. L-BFGS from r0.
    Returns (readout, {start, end}: the weighted energy)."""
    lg, b = S["lg"], S["b"]
    W, u = (torch.from_numpy(a) for a in tank_params(lg))
    K, K2 = lg.K, lg.K @ lg.K
    kd, k2d = torch.from_numpy(np.diag(K).copy()), torch.from_numpy(np.diag(K2).copy())
    tr = slice(0, S["ntr"])
    X = torch.from_numpy(S["X"][tr])
    I = torch.from_numpy(inputs(lg, S["X"][tr]))                                      # teacher-forced
    starts = torch.arange(b, S["T"] - ahead - 1, stride)
    nr, Q, C, N = X.shape[0], S["Q"], lg.C, lg.N
    z0 = torch.from_numpy(S["Z"][tr])[:, starts].reshape(nr, len(starts), Q, C, N)

    def path_errors(r):
        z, prev_own, sq = z0, X[:, starts], []
        for j in range(1, ahead + 1):
            f = torch.cat([z.reshape(nr, len(starts), Q, C * N), torch.ones(nr, len(starts), Q, 1, dtype=z.dtype)], -1)
            own = f @ r                                                                 # x_q(t + j), own path
            truth = X[:, starts + j]
            sq.append(((own - truth) ** 2).mean())
            tf = I[:, starts + j]                                                       # teacher-forced inputs
            c0 = own
            c1 = tf[..., 1] + kd * (own - truth)                                        # own term swapped in
            c2 = tf[..., 2] + k2d * (prev_own - X[:, starts + j - 1])
            z = z @ W.T + torch.stack([c0, c1, c2], -1)[..., None] * u
            prev_own = own
        return torch.stack(sq)

    r = torch.tensor(r0, dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        weights = 1.0 / path_errors(r)
    opt = torch.optim.LBFGS([r], max_iter=iterations, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        e = (weights * path_errors(r)).sum()
        e.backward()
        return e

    with torch.no_grad():
        start = float((weights * path_errors(r)).sum())
    opt.step(closure)
    with torch.no_grad():
        end = float((weights * path_errors(r)).sum())
    return r.detach().numpy(), {"start": start / ahead, "end": end / ahead}


# --------------------------------------------------------------------------------------------------- one setting


def setting(cfg, seed, k, q):
    t0 = time.time()
    S = world(cfg, seed, k, q)
    p = S["p"]
    te = slice(S["ntr"], S["ntr"] + S["nte"])
    Fte = with_one(S["Z"][te])
    row = {"layout": k, "q": q}

    # the closed form, and a check that the tanks reproduce the graph's own predictions
    r_sh, lam = closed(S, choose=False)
    row["closed"] = {"ridge": lam, "one_tick": score_one(S, apply(r_sh, Fte))[0],
                     "graph_check": float(np.max(np.abs(apply(r_sh, Fte) - S["yhat_graph"][te])))}
    row["exact_over_sigma2"] = score_one(S, apply(r_sh, Fte))[1]
    r_v, lam_v = closed(S, shared=False)
    row["closed_vertex"] = {"ridge": lam_v, "one_tick": score_one(S, apply(r_v, Fte))[0]}

    # local rules
    row["conditioning"] = conditioning(S)
    for name, shared, scaled, step in (("delta", True, False, p["step"]), ("delta_vertex", False, False, p["step"]),
                                       ("delta_scaled", True, True, p["step_scaled"])):
        after = delta(S, shared, step, max(p["passes"]), scaled)
        row[name] = {str(n): score_one(S, apply(after[n - 1], Fte))[0] for n in p["passes"]}
    r_rls = rls(S, lam)
    row["rls"] = {"one_tick": score_one(S, apply(r_rls, Fte))[0],
                  "max_diff_from_closed": float(np.max(np.abs(r_rls - r_sh)) / np.max(np.abs(r_sh)))}

    # horizons: untied path readouts
    fwd, back = {}, {}
    for kk in range(1, p["path"] + 1):
        rk, _ = closed(S, lag=kk)
        fwd[str(kk)] = score_ahead(S, apply(rk, Fte), kk)
        rb, _ = closed(S, lag=-kk)
        e = ((apply(rb, Fte)[:, S["b"]:] - S["clean"][:, S["b"] - kk:S["T"] - kk]) ** 2).mean()
        back[str(kk)] = float(e / S["sigma"] ** 2)
    row["forward"], row["backward"] = fwd, back
    row["rolled_one_step"] = rolled(S, r_sh, p["rolled"], p["start_every"])

    # tied: the one-step readout learned from its own path
    r_t, energy = tied(S, r_sh, p["path"], p["tied_stride"], p["tied_iterations"])
    row["tied"] = {"one_tick": score_one(S, apply(r_t, Fte))[0], "energy": energy,
                   "rolled": rolled(S, r_t, p["rolled"], p["start_every"])}
    row["seconds"] = time.time() - t0
    print(f"layout {k} q {q:g}: closed {row['closed']['one_tick']:.4f}, delta {row['delta']}, vertex "
          f"{row['delta_vertex']}, rls {row['rls']['one_tick']:.4f}; tied {row['tied']['one_tick']:.4f}; rolled 64 "
          f"{row['rolled_one_step']['64']:.3f} vs tied {row['tied']['rolled']['64']:.3f} ({row['seconds']:.0f} s)",
          flush=True)
    return row


def run(cfg: dict, seed: int):
    torch.set_num_threads(1)
    p = cfg["p0"]
    rows_ = []
    for k in range(p["layouts"]):
        for q in p["levels"]:
            row, _ = finished((k, f"{q:g}"), lambda k=k, q=q: (setting(cfg, seed, k, q), {}))
            rows_.append(row)
    return {"rows": rows_}, {}


if __name__ == "__main__":
    main("p0", run)
