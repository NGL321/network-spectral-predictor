"""A check toward what follows S8r: the graph's inference run as relaxation (predictive coding), on S2a's setting.

Not a registered stage. S2a tracks a hidden body with the graph's own Kalman filter, the precisions carried from tick to
tick in closed form. Here the same graph (told the true axes, S2's `perfect` arm, so only inference differs) infers the
hidden body by descending its energy over the last L + 1 ticks,

    E = sum_{t = T-L}^{T} sum_q w(t) (x_q(t) - xhat_q(t))^2,        w(t) = 1 / s2(t), the innovations' variance

with the sensed copies clamped to their readings and the hidden copies' states free; states leaving the window are
committed. With linear readouts and tanks, xhat moves linearly with the hidden states: a hidden state at tau moves every
copy's prediction at tau + 1 + k by H[k], the graph's impulse response, so a hidden state's gradient is its own error
and its neighbours' later errors returned through the edges and the tanks' memory (local in space, back over L ticks
in time). Relaxed three ways, warm-started from the last tick:

    exact        the window's minimum, solved (the ceiling for each L)
    value        K steps of gradient descent on the hidden states (value units move, error units follow)
    innovation   K steps on the hidden copies' own errors (their error units), the states following from them; the
                 same minimum, far better conditioned, since a hidden copy's own prior is then the identity

L = 0 is one-step temporal predictive coding (Millidge, Tang, Osanlouy, Harper and Bogacz 2024): the hidden state at T
enters no error but its own, so it stays at its prediction. Scored as S2 scores: the sensed copies' one-step error on
the clean next tilt over sigma^2, as a ratio to the exact partial filter (the true model given the same readings).

    python experiments/s2a_relax_check.py                  # seed 0, layout 0, main level: the full grid
    python experiments/s2a_relax_check.py --more           # the key settings on three more layouts
"""

from __future__ import annotations

import argparse
import time

import common  # puts Part 2's experiments on the path; CONFIGS
import numpy as np
import torch
from g1_memory import data, tank_reference
from g3s_true_axes import true_params

from nsp import config, sheaf
from nsp import pgraph as pg
from nsp import pgraph_ss as ss
from nsp import reservoir as rs

CFG = config.load(common.CONFIGS / "s2.toml")


def build(seed=0, k=0, q=1e-7):
    """S2's setting for one layout and level, one body hidden, the graph told the true axes (its `perfect` arm)."""
    p = CFG["s2"]
    w = config.world_from(CFG)
    b, sigma, n, T = p["burn"], p["noise"] * p["amplitude"], p["n"], p["steps"]
    ntr = p["train_runs"]
    fit, val = slice(0, ntr - p["val_runs"]), slice(ntr - p["val_runs"], ntr)
    train_all, test = slice(0, ntr), slice(ntr, ntr + p["test_runs"])
    lrng = np.random.default_rng([seed, k])
    P = sheaf.layout(n, lrng, p["box"], p["min_sep"])
    edges = sheaf.add_chords(P, sheaf.angular_ring(P), p["chords"], lrng)
    springs = [tuple(sorted(e)) for e in edges]
    Phi = sheaf.exact_step(w, P, edges)
    P0 = rs.initial_covariance(n, p["amplitude"], w.omega0)
    i = p["r1_levels"].index(q)
    _, Ytr = data(w, P, edges, p, q, ntr, np.random.default_rng([seed, k, i, 0]))
    Xte, Yte = data(w, P, edges, p, q, p["test_runs"], np.random.default_rng([seed, k, i, 1]))
    clean_next = Xte[:, b + 1:][..., rs.position_index(n)].reshape(Yte[:, b + 1:].shape)
    clean_q = clean_next.reshape(clean_next.shape[:2] + (2 * n,)).transpose(0, 2, 1)
    _, mus = tank_reference(P, edges, Ytr, Yte, b, p)
    Y = torch.from_numpy(np.concatenate([Ytr, Yte]).transpose(0, 2, 3, 1).copy())
    spec = pg.Spec.build(n, springs, "diff", 2, p["r"], 0)
    g = pg.Graph.make(spec, n, 2, T, np.random.default_rng(0), p["reservoir"], tuple(mus) + (0j,), share=p["share"],
                      split=p["split"], hops=2, send="now", mu=float("inf"))
    g.params = true_params(g.spec, P)
    pg.select_ridge(g, Y[train_all], fit, val, b, pg.FINE_RIDGES)
    with torch.no_grad():
        out = g.forward(Y, train_all, b)
    order = np.random.default_rng([seed, k, 200]).permutation(n)          # S2's stream: which bodies go unsensed
    sensed = np.ones(2 * n, bool)
    sensed[2 * int(order[0]):2 * int(order[0]) + 2] = False
    _, xpart, _ = rs.kalman_partial(Phi, q, sigma**2, P0, Yte.reshape(Yte.shape[:2] + (-1,)), sensed)
    return {"b": b, "sigma": sigma, "lg": ss.linear_graph(g, out["Rv"]), "s2": ss.innovations(Y[train_all],
            out["yhat"][train_all], b), "Xq": Y[test].numpy().reshape(p["test_runs"], 2 * n, T), "clean_q": clean_q,
            "sensed": sensed, "xpart": xpart.transpose(0, 2, 1), "prior": p["amplitude"] ** 2 + sigma**2}


def score(S, pred, copies):
    """S2's score: mean squared error on the clean next tilt of the given copies, over sigma^2. pred (runs, 2n, T)."""
    return float(((pred[:, copies, S["b"]:-1] - S["clean_q"][:, copies]) ** 2).mean() / S["sigma"] ** 2)


def impulse(lg, hid, L):
    """H[k] (Q, H): a unit change in hidden copy j's state at tau moves every copy's prediction at tau + 1 + k."""
    E = np.zeros((lg.Q, len(hid)))
    E[hid, np.arange(len(hid))] = 1.0
    dz = lg.B1 @ E
    out = [lg.R @ dz]
    dz = lg.A @ dz + lg.B2 @ E
    for _ in range(L):
        out.append(lg.R @ dz)
        dz = lg.A @ dz
    return np.stack(out)


def window(nw, first, ticks, H, hid, obs, Q, wt, prior):
    """The window's linear least squares, errors e = c - D u over the hidden states u (tau-major): D's sensed and
    hidden rows, their weights, and what each relaxation needs."""
    Hn = len(hid)
    rows_s, rows_h, ws, wh = [], [], [], []
    for i in range(nw):
        Dq = np.zeros((Q, nw * Hn))
        for tau in range(i):
            Dq[:, tau * Hn:(tau + 1) * Hn] = H[i - 1 - tau]
        Dh = Dq[hid].copy()
        Dh[np.arange(Hn), i * Hn + np.arange(Hn)] -= 1.0
        rows_h.append(Dh)
        wh.append(np.full(Hn, 1.0 / prior if (first and i == 0) else wt(ticks[i])))
        if not (first and i == 0):
            rows_s.append(Dq[obs])
            ws.append(np.full(len(obs), wt(ticks[i])))
    Ds = np.concatenate(rows_s) if rows_s else np.zeros((0, nw * Hn))
    Dh, Ws, Wh = np.concatenate(rows_h), (np.concatenate(ws) if ws else np.zeros(0)), np.concatenate(wh)
    A = Ds.T @ (Ws[:, None] * Ds) + Dh.T @ (Wh[:, None] * Dh)
    Dh_inv = np.linalg.inv(Dh)
    M = Ds @ Dh_inv
    A_err = np.diag(Wh) + M.T @ (Ws[:, None] * M)
    return {"Ds": Ds, "Dh": Dh, "Ws": Ws, "Wh": Wh, "A": A, "Ainv": np.linalg.inv(A), "Dh_inv": Dh_inv, "M": M,
            "eta": 1.0 / np.linalg.eigvalsh(A)[-1], "eta_err": 1.0 / np.linalg.eigvalsh(A_err)[-1]}


def relax(S, L, form="exact", K=0):
    """Online inference over the test runs, one tick at a time. Returns (predictions (runs, Q, T): index t predicts
    t + 1; the hidden copies' latest estimates (runs, Q, T))."""
    lg, X, sensed, prof, prior = S["lg"], S["Xq"], S["sensed"], S["s2"], S["prior"]
    runs, Q, T = X.shape
    hid, obs = np.flatnonzero(~sensed), np.flatnonzero(sensed)
    Hn = len(hid)
    H = impulse(lg, hid, L)

    def wt(t):
        return 1.0 / (prof[t] if t < len(prof) - 1 else prof[-1])

    pred_out, est_out = np.empty((runs, Q, T)), np.array(X, copy=True)
    zc, xc_prev = np.zeros((runs, lg.S)), np.zeros((runs, Q))      # the tanks and x before the window, committed
    w0, u, cache = 0, np.zeros((runs, 0)), {}
    for t in range(T):
        nw = t - w0 + 1
        xb = X[:, :, w0:t + 1].copy()
        xb[:, hid] = 0.0
        z, prev = zc.copy(), xc_prev
        pb = np.empty((runs, Q, nw + 1))                            # pb[..., i]: x(w0 + i) predicted, hidden at 0
        pb[:, :, 0] = (z @ lg.R.T + lg.r0) if w0 > 0 else lg.r0
        for i in range(nw):
            z = z @ lg.A.T + xb[:, :, i] @ lg.B1.T + prev @ lg.B2.T
            prev = xb[:, :, i]
            pb[:, :, i + 1] = z @ lg.R.T + lg.r0
        key = nw if w0 >= len(prof) - 1 else None                   # weights stationary: build once
        if key is None or key not in cache:
            C = window(nw, w0 == 0, range(w0, t + 1), H, hid, obs, Q, wt, prior)
            if key is not None:
                cache[key] = C
        else:
            C = cache[key]
        cs = (np.concatenate([X[:, obs, w0 + i] - pb[:, obs, i] for i in range(nw) if w0 + i > 0], 1)
              if C["Ds"].shape[0] else np.zeros((runs, 0)))
        ch = np.concatenate([-pb[:, hid, i] for i in range(nw)], 1)
        bvec = C["Ds"].T @ (C["Ws"][:, None] * cs.T) + C["Dh"].T @ (C["Wh"][:, None] * ch.T)
        if form == "exact":
            u = (C["Ainv"] @ bvec).T
        else:
            new = pb[:, hid, nw - 1] + 0.0                            # the new state starts at its prediction
            u = np.concatenate([u, new], 1) if u.shape[1] == (nw - 1) * Hn else u
            if form == "value":
                for _ in range(K):
                    u = u - C["eta"] * (C["A"] @ u.T - bvec).T
            else:
                a = ch - u @ C["Dh"].T                               # the hidden copies' own errors
                for _ in range(K):
                    es = cs - ((ch - a) @ C["Dh_inv"].T) @ C["Ds"].T
                    a = a - C["eta_err"] * (C["Wh"] * a + (es * C["Ws"]) @ C["M"])
                u = (ch - a) @ C["Dh_inv"].T
        nxt = pb[:, :, nw].copy()
        for tau in range(nw):
            nxt += u[:, tau * Hn:(tau + 1) * Hn] @ H[nw - 1 - tau].T
        pred_out[:, :, t] = nxt
        est_out[:, hid, t] = u[:, (nw - 1) * Hn:]
        if nw == L + 1:                                             # the oldest state leaves: commit it
            xw = X[:, :, w0].copy()
            xw[:, hid] = u[:, :Hn]
            zc = zc @ lg.A.T + xw @ lg.B1.T + xc_prev @ lg.B2.T
            xc_prev, u, w0 = xw, u[:, Hn:], w0 + 1
    return pred_out, est_out


def report(S, settings):
    sc, hc = np.flatnonzero(S["sensed"]), np.flatnonzero(~S["sensed"])
    base = score(S, S["xpart"], sc)

    def hidden(est):
        return float(((est[:, hc, S["b"] + 1:] - S["clean_q"][:, hc]) ** 2).mean() / S["sigma"] ** 2)

    pk, ek = ss.kalman(S["lg"], S["Xq"], S["sensed"], S["s2"], S["prior"])
    print(f"  the graph's Kalman filter: x{score(S, pk, sc) / base:.4f} the exact partial filter's error;"
          f" hidden body's estimate {hidden(ek):.2f} sigma^2", flush=True)
    for L, form, K in settings:
        t0 = time.time()
        pr, es = relax(S, L, form, K)
        print(f"  L {L:>3}  {form:>10}  K {K:>2}:  x{score(S, pr, sc) / base:.4f}; hidden body's estimate"
              f" {hidden(es):8.2f} sigma^2   ({time.time() - t0:.0f} s)", flush=True)


GRID = ([(L, "exact", 0) for L in (0, 1, 4, 16, 32, 64, 128)]
        + [(L, f, K) for L in (64, 128) for f, K in (("value", 3), ("value", 30), ("innovation", 1), ("innovation", 3),
                                                     ("innovation", 10))])
KEY = [(64, "exact", 0), (128, "exact", 0), (128, "value", 30), (128, "innovation", 10)]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--more", action="store_true", help="the key settings on three more layouts")
    a = ap.parse_args()
    torch.set_num_threads(1)
    for seed, k, grid in ([(0, 1, KEY), (0, 2, KEY), (1, 0, KEY)] if a.more else [(0, 0, GRID)]):
        print(f"seed {seed}, layout {k}, main level, one body hidden, the graph told the true axes:", flush=True)
        report(build(seed, k), grid)
